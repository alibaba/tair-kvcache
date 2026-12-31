#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "src/master/common/env_util.h"
#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/meta//test/meta_indexer_test_base.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_async_redis_backend.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_redis_backend.h"
#include "src/master/meta/meta_storage_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/meta/query_executor.h"
#include "src/master/meta/storage_usage_data.h"
#include "src/master/meta/types.h"
#include "src/master/meta/utils.h"
#include "src/master/metrics/metrics_collector.h"
#include "src/master/metrics/metrics_registry.h"

using namespace kv_cache_manager;

namespace {
// Helper: read the persistent backend's storage type through the new
// MetaStorageBackendManager indirection. MetaIndexer no longer exposes a raw
// `storage_` member - the backend lives inside `backend_manager_`.
std::string GetPersistentStorageType(const MetaIndexer &indexer) {
    return indexer.backend_manager_->persistent_backend_->GetStorageType();
}

class MalformedLocationReadBackend : public MetaLocalBackend {
public:
    enum class Shape {
        kShortOuter,
        kShortInner,
        kNullValueWithOk,
    };

    void SetShape(Shape shape) { shape_ = shape; }

    std::vector<ErrorCode> GetLocations(RequestContext * /*request_context*/,
                                        const KeyTypeVec & /*keys*/,
                                        CacheLocationMapVector &out_locations) noexcept override {
        out_locations.clear();
        return {EC_OK};
    }

    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext * /*request_context*/,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     LocationsPerKey &out_locations) noexcept override {
        if (shape_ == Shape::kShortOuter) {
            out_locations.clear();
            return {};
        }
        if (shape_ == Shape::kShortInner) {
            out_locations.assign(keys.size(), CacheLocationVector{});
            return std::vector<std::vector<ErrorCode>>(keys.size());
        }
        out_locations.resize(keys.size());
        std::vector<std::vector<ErrorCode>> result(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
            result[i].assign(location_ids[i].size(), EC_OK);
        }
        return result;
    }

    std::vector<std::vector<ErrorCode>> GetLocationsForMaintenance(RequestContext *request_context,
                                                                   const KeyTypeVec &keys,
                                                                   const LocationIdsPerKey &location_ids,
                                                                   LocationsPerKey &out_locations) noexcept override {
        return GetLocations(request_context, keys, location_ids, out_locations);
    }

    std::vector<ErrorCode> GetLocationValues(RequestContext * /*request_context*/,
                                             const KeyTypeVec &keys,
                                             LocationsPerKey &out_locations) noexcept override {
        if (shape_ == Shape::kShortOuter) {
            out_locations.clear();
            return {EC_OK};
        }
        out_locations.assign(keys.size(), CacheLocationVector{});
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode> GetLocationValuesCompact(RequestContext * /*request_context*/,
                                                    const KeyType * /*keys*/,
                                                    size_t key_count,
                                                    CompactLocationsPerKey &out_locations) noexcept override {
        if (shape_ == Shape::kShortOuter) {
            out_locations.Clear();
            return {EC_OK};
        }
        out_locations.Clear(key_count);
        for (size_t i = 0; i < key_count; ++i) {
            out_locations.FinishKey();
        }
        return std::vector<ErrorCode>(key_count, EC_OK);
    }

private:
    Shape shape_ = Shape::kShortOuter;
};

class PagedTrimBackend : public MetaLocalBackend {
public:
    ErrorCode ListKeys(RequestContext *,
                       const std::string &,
                       int64_t,
                       std::string &out_next_cursor,
                       KeyTypeVec &out_keys) noexcept override {
        ++list_count;
        out_keys.clear();
        if (list_count == 1) {
            out_next_cursor = "1";
        } else {
            out_next_cursor = SCAN_BASE_CURSOR;
            out_keys = {11, 22};
        }
        return EC_OK;
    }

    std::vector<ErrorCode> ForceDelete(RequestContext *request_context, const KeyTypeVec &keys) noexcept override {
        force_deleted_keys = keys;
        return MetaLocalBackend::Delete(request_context, keys);
    }

    bool Sync(const KeyTypeVec &keys) noexcept override {
        synced_keys = keys;
        ++sync_count;
        return sync_result;
    }

    int list_count = 0;
    int sync_count = 0;
    bool sync_result = true;
    KeyTypeVec force_deleted_keys;
    KeyTypeVec synced_keys;
};

// A deterministic async persistent view: accepted writes remain invisible
// until Drain(), while reads keep returning the pre-delete value.
class DeferredRecoveryRmwBackend : public MetaLocalBackend {
public:
    using MetaLocalBackend::GetLocations;

    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *context,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &ids,
                                                     LocationsPerKey &locations) noexcept override {
        ++target_read_calls;
        return MetaLocalBackend::GetLocations(context, keys, ids, locations);
    }

    std::vector<std::vector<ErrorCode>> GetLocationsForMaintenance(RequestContext *context,
                                                                   const KeyTypeVec &keys,
                                                                   const LocationIdsPerKey &ids,
                                                                   LocationsPerKey &locations) noexcept override {
        ++maintenance_read_calls;
        return MetaLocalBackend::GetLocationsForMaintenance(context, keys, ids, locations);
    }

    std::vector<ErrorCode> Delete(RequestContext *, const KeyTypeVec &keys) noexcept override {
        if (on_delete) {
            on_delete();
        }
        pending.emplace_back([this, keys] { (void)MetaLocalBackend::Delete(nullptr, keys); });
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        pending.emplace_back([this, keys, locations, properties] {
            (void)MetaLocalBackend::Upsert(nullptr, keys, locations, properties);
        });
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties,
                                  const std::vector<ErrorCode> &previous_error_codes) noexcept override {
        if (previous_error_codes.size() != keys.size()) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        auto results = previous_error_codes;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (results[i] == EC_OK) {
                results[i] = Upsert(context, {keys[i]}, {locations[i]}, {properties[i]}).front();
            }
        }
        return results;
    }

    bool Sync(const KeyTypeVec &) noexcept override {
        ++sync_calls;
        if (on_sync) {
            on_sync();
        }
        // A newly introduced business-side barrier would fail until the
        // test explicitly permits consumption, instead of hanging the test.
        return pending.empty();
    }

    void Drain() {
        auto writes = std::move(pending);
        pending.clear();
        for (auto &write : writes) {
            write();
        }
    }

    int sync_calls = 0;
    int target_read_calls = 0;
    int maintenance_read_calls = 0;
    std::function<void()> on_sync;
    std::function<void()> on_delete;
    std::vector<std::function<void()>> pending;
};
} // namespace

class MetaIndexerTest : public MetaIndexerTestBase, public TESTBASE {
public:
    void SetUp() override;

    void TearDown() override {}

    ErrorCode InitIndexer(const std::string &configStr);
};

void MetaIndexerTest::SetUp() {
    meta_indexer_ = std::make_shared<MetaIndexer>();
    request_context_ = std::make_shared<RequestContext>("test_trace_id");
}

ErrorCode MetaIndexerTest::InitIndexer(const std::string &configStr) {
    auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    meta_indexer_config->FromJsonString(configStr);
    std::string local_path = GetPrivateTestRuntimeDataPath() + "meta_local_backend_file1";
    meta_indexer_config->meta_storage_backend_config_->SetStorageUri("file://" + local_path);
    return meta_indexer_->Init(/*instance_id*/ "test", meta_indexer_config);
}

TEST_F(MetaIndexerTest, TestInit) {
    // test success
    std::string configStr = R"({
        "max_key_count" : 100, "mutex_shard_num" : 8,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(configStr));
    ASSERT_EQ(100, meta_indexer_->max_key_count_);
    ASSERT_EQ(7, meta_indexer_->mutex_shard_mask_);
    ASSERT_EQ(META_LOCAL_BACKEND_TYPE_STR, GetPersistentStorageType(*meta_indexer_));

    // test failed
    ASSERT_EQ(ErrorCode::EC_BADARGS, meta_indexer_->Init(/*instance_id*/ "test", nullptr));

    auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    meta_indexer_config->meta_storage_backend_config_ = nullptr;
    ASSERT_EQ(EC_BADARGS, meta_indexer_->Init(/*instance_id*/ "test", meta_indexer_config));

    configStr = R"({
        "meta_storage_backend_config" : { "storage_type" : "test" }
    })";
    ASSERT_EQ(EC_ERROR, InitIndexer(configStr));

    configStr = R"({
        "max_key_count" : 100, "mutex_shard_num" : 10,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_CONFIG_ERROR, InitIndexer(configStr));

    configStr = R"({
        "max_key_count" : 100, "mutex_shard_num" : 0,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_CONFIG_ERROR, InitIndexer(configStr));

    configStr = R"({
        "max_key_count" : 100, "mutex_shard_num" : 128,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_CONFIG_ERROR, InitIndexer(configStr));
}

TEST_F(MetaIndexerTest, TestIsRecoveringReflectsBackendState) {
    EXPECT_FALSE(meta_indexer_->IsRecovering());
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count": 100,
        "mutex_shard_num": 8,
        "meta_storage_backend_config": {"storage_type": "local"}
    })"));
    EXPECT_FALSE(meta_indexer_->IsRecovering());

    auto &state = meta_indexer_->backend_manager_->recover_state_;
    state.store(MetaStorageBackendManager::RecoverState::kRecover, std::memory_order_release);
    EXPECT_TRUE(meta_indexer_->IsRecovering());
    state.store(MetaStorageBackendManager::RecoverState::kRunning, std::memory_order_release);
    EXPECT_FALSE(meta_indexer_->IsRecovering());
}

TEST_F(MetaIndexerTest, UpdateCacheKeyMetaPreservesSnapshotsAndOnlyChangesLiveReplicas) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count": 100, "mutex_shard_num": 8,
        "meta_storage_backend_config": {"storage_type": "local"},
        "meta_cache_policy_config": {"capacity": 0}
    })"));
    CacheLocationMapVector maps(1);
    const std::vector<CacheLocationStatus> statuses{CLS_SERVING, CLS_WRITING, CLS_DELETING, CLS_NEW, CLS_NOT_FOUND};
    for (size_t i = 0; i < statuses.size(); ++i) {
        auto loc = std::make_shared<CacheLocation>(*MakeLocation(std::to_string(i), "uri_" + std::to_string(i)));
        loc->set_status(statuses[i]);
        loc->set_cache_key_meta("D");
        ASSERT_TRUE(loc->set_location_spec_checksum(loc->SpecName(0), "checksum"));
        maps[0].emplace(loc->id(), loc);
    }
    PropertyMapVector props(1);
    props[0]["preserved"] = "value";
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {10}, maps, props).ec);
    CacheLocationMapVector before;
    ASSERT_EQ(EC_OK, meta_indexer_->GetLocations(request_context_.get(), {10}, before).ec);
    const auto key_count = meta_indexer_->GetKeyCount();
    const auto location_count = meta_indexer_->GetLocationCount();
    const std::string binary_meta("P\0", 2);
    ASSERT_EQ(EC_OK, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {10, 11, 10}, binary_meta).ec);
    EXPECT_EQ(key_count, meta_indexer_->GetKeyCount());
    EXPECT_EQ(location_count, meta_indexer_->GetLocationCount());
    CacheLocationMapVector after;
    PropertyMapVector after_props;
    ASSERT_EQ(EC_OK, meta_indexer_->Get(request_context_.get(), {10}, after, after_props).ec);
    ASSERT_EQ(5u, after[0].size());
    ASSERT_EQ(1u, after_props.size());
    EXPECT_EQ("value", after_props[0].at("preserved"));
    for (size_t i = 0; i < statuses.size(); ++i) {
        const auto &old_loc = before[0].at(std::to_string(i));
        const auto &new_loc = after[0].at(std::to_string(i));
        EXPECT_EQ("D", old_loc->cache_key_meta());
        EXPECT_EQ(i < 2 ? binary_meta : "D", new_loc->cache_key_meta());
        EXPECT_EQ(old_loc->status(), new_loc->status());
        EXPECT_EQ(old_loc->create_time(), new_loc->create_time());
        EXPECT_EQ(old_loc->SpecUriString(0), new_loc->SpecUriString(0));
        EXPECT_EQ("checksum", new_loc->SpecChecksum(0));
    }
    std::vector<bool> exists;
    ASSERT_EQ(EC_OK, meta_indexer_->Exist(request_context_.get(), {11}, exists).ec);
    EXPECT_FALSE(exists[0]);
    EXPECT_EQ(EC_OK, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {}, "P").ec);
    EXPECT_EQ(EC_BADARGS, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {10}, std::string(257, 'x')).ec);
    ASSERT_EQ(EC_OK, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {10}, "").ec);
    ASSERT_EQ(EC_OK, meta_indexer_->GetLocations(request_context_.get(), {10}, after).ec);
    EXPECT_TRUE(after[0].at("0")->cache_key_meta().empty());
    EXPECT_EQ("D", after[0].at("2")->cache_key_meta());
}

TEST_F(MetaIndexerTest, UpdateCacheKeyMetaDrainsAcceptedAsyncWritesBeforeReadAndPersistsReplacement) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count":100, "mutex_shard_num":8,
        "meta_storage_backend_config":{"storage_type":"local"},
        "meta_cache_policy_config":{"capacity":0}
    })"));
    auto backend = std::make_unique<DeferredRecoveryRmwBackend>();
    auto *queued = backend.get();
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    ASSERT_EQ(EC_OK, backend->Init("test", config));
    ASSERT_EQ(EC_OK, backend->Open());
    auto loc = std::make_shared<CacheLocation>(*MakeLocation("live", "new-uri"));
    loc->set_status(CLS_WRITING);
    loc->set_cache_key_meta("D");
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, queued->Upsert(nullptr, {42}, {{{"live", loc}}}, PropertyMapVector(1)));
    auto &manager = *meta_indexer_->backend_manager_;
    ASSERT_EQ(EC_OK, manager.persistent_backend_->Close());
    manager.persistent_backend_ = std::move(backend);
    manager.cache_backend_.reset();
    // A failed barrier must not interpret a queued write as a cache miss.
    const auto blocked = meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {42}, "P");
    ASSERT_EQ(1u, blocked.error_codes.size());
    EXPECT_EQ(EC_TIMEOUT, blocked.error_codes[0]);
    queued->on_sync = [queued] { queued->Drain(); };
    ASSERT_EQ(EC_OK, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {42}, "P").ec);
    // The next ordinary RMW need not issue its own barrier to see this value.
    EXPECT_TRUE(queued->pending.empty());
    CacheLocationMapVector persisted;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, queued->GetLocations(nullptr, {42}, persisted));
    EXPECT_EQ("P", persisted[0].at("live")->cache_key_meta());
    EXPECT_EQ("new-uri", persisted[0].at("live")->SpecUriString(0));
    EXPECT_EQ(CLS_WRITING, persisted[0].at("live")->status());
}

TEST_F(MetaIndexerTest, UpdateCacheKeyMetaSkipsDivergentReplicaSwapAndWaitsForAcceptedWrites) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count":100, "mutex_shard_num":8,
        "meta_storage_backend_config":{"storage_type":"local"},
        "meta_cache_policy_config":{"capacity":0}
    })"));
    const auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    auto persistent = std::make_unique<DeferredRecoveryRmwBackend>();
    auto *queued = persistent.get();
    auto hot = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, persistent->Init("persistent", config));
    ASSERT_EQ(EC_OK, persistent->Open());
    ASSERT_EQ(EC_OK, hot->Init("hot", config));
    ASSERT_EQ(EC_OK, hot->Open());

    const auto location = [&](const std::string &id, const std::string &uri, CacheLocationStatus status) {
        auto row = std::make_shared<CacheLocation>(*MakeLocation(id, uri));
        row->set_create_time(42);
        row->set_status(status);
        row->set_cache_key_meta("old");
        return row;
    };
    const auto live = location("live", "uri-c", CLS_SERVING);
    const KeyVector keys{41, 42};
    const CacheLocationMapVector cold_maps{
        {{"source", location("source", "uri-a", CLS_SERVING)}, {"target", location("target", "uri-b", CLS_WRITING)}},
        {{"live", live}}};
    const CacheLocationMapVector hot_maps{
        {{"source", location("source", "uri-b", CLS_SERVING)}, {"target", location("target", "uri-a", CLS_DELETING)}},
        {{"live", live}}};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), queued->Put(nullptr, keys, cold_maps, PropertyMapVector(2)));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), hot->Put(nullptr, keys, hot_maps, PropertyMapVector(2)));
    auto &manager = *meta_indexer_->backend_manager_;
    manager.persistent_backend_->Close();
    manager.persistent_backend_ = std::move(persistent);
    manager.cache_backend_ = std::move(hot);
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);

    const auto update = meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), keys, "new");
    EXPECT_EQ(EC_PARTIAL_OK, update.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH, EC_OK}), update.error_codes);
    queued->Drain();
    CacheLocationMapVector stored;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), queued->GetLocations(nullptr, keys, stored));
    EXPECT_TRUE(stored[0].at("source")->Equals(*cold_maps[0].at("source")));
    EXPECT_TRUE(stored[0].at("target")->Equals(*cold_maps[0].at("target")));
    EXPECT_EQ("new", stored[1].at("live")->cache_key_meta());
    CacheLocationMapVector current;
    ASSERT_EQ(EC_OK, meta_indexer_->GetLocations(request_context_.get(), keys, current).ec);
    EXPECT_TRUE(current[0].at("source")->Equals(*hot_maps[0].at("source")));
    EXPECT_TRUE(current[0].at("target")->Equals(*hot_maps[0].at("target")));
    EXPECT_EQ("new", current[1].at("live")->cache_key_meta());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), queued->Upsert(nullptr, {41}, {hot_maps[0]}, PropertyMapVector(1)));
    const auto blocked = meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {41}, "refreshed");
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT}), blocked.error_codes);
    ASSERT_EQ(1u, queued->pending.size());
    queued->on_sync = [queued] { queued->Drain(); };
    ASSERT_EQ(EC_OK, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {41}, "refreshed").ec);
    queued->Drain();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), queued->GetLocations(nullptr, {41}, stored));
    EXPECT_EQ("refreshed", stored[0].at("source")->cache_key_meta());
    EXPECT_EQ("uri-b", stored[0].at("source")->SpecUriString(0));
    EXPECT_TRUE(stored[0].at("target")->Equals(*hot_maps[0].at("target")));
}

TEST_F(MetaIndexerTest, CachedAsyncRedisRefreshAndDeleteAdmissionUseHotView) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count":100, "mutex_shard_num":8,
        "meta_storage_backend_config":{"storage_type":"local"},
        "meta_cache_policy_config":{"capacity":0}
    })"));
    class AsyncRedisPrimary : public DeferredRecoveryRmwBackend {
    public:
        std::string GetStorageType() noexcept override { return META_ASYNC_REDIS_BACKEND_TYPE_STR; }

        std::vector<ErrorCode> GetLocations(RequestContext *context,
                                            const KeyTypeVec &keys,
                                            CacheLocationMapVector &locations) noexcept override {
            ++full_read_calls;
            return MetaLocalBackend::GetLocations(context, keys, locations);
        }

        int full_read_calls = 0;
    };
    auto persistent = std::make_unique<AsyncRedisPrimary>();
    auto *queued = persistent.get();
    auto hot = std::make_unique<MetaLocalBackend>();
    const auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    ASSERT_EQ(EC_OK, persistent->Init("persistent", config));
    ASSERT_EQ(EC_OK, persistent->Open());
    ASSERT_EQ(EC_OK, hot->Init("hot", config));
    ASSERT_EQ(EC_OK, hot->Open());

    const KeyVector keys{42};
    auto row = std::make_shared<CacheLocation>(*MakeLocation("live", "uri"));
    row->set_status(CLS_SERVING);
    row->set_cache_key_meta("old");
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, queued->Put(nullptr, keys, {{{"live", row}}}, {{}}));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, hot->Put(nullptr, keys, {{{"live", row}}}, {{}}));
    auto &manager = *meta_indexer_->backend_manager_;
    ASSERT_EQ(EC_OK, manager.persistent_backend_->Close());
    manager.persistent_backend_ = std::move(persistent);
    manager.cache_backend_ = std::move(hot);
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);

    ASSERT_EQ(EC_OK, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), keys, "refreshed").ec);
    ASSERT_EQ(1u, queued->pending.size());
    const auto mark_deleting = [](const std::vector<ErrorCode> &codes,
                                  const LocationIdVector &,
                                  size_t,
                                  CacheLocationVector &locations,
                                  PropertyMap &) -> LocationModifierResult {
        if (codes[0] != EC_OK) {
            return {MA_FAIL, codes};
        }
        auto deleting = std::make_shared<CacheLocation>(*locations[0]);
        deleting->set_status(CLS_DELETING);
        locations[0] = std::move(deleting);
        return {MA_OK, {EC_OK}};
    };
    const auto admission = meta_indexer_->ReadModifyWriteLocation(
        request_context_.get(), keys, {{"live"}}, mark_deleting, true, false, LocationDeleteCheck::kAdmission);
    ASSERT_EQ(EC_OK, admission.ec);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), admission.per_location_error_codes);
    EXPECT_EQ(2u, queued->pending.size());
    CacheLocationMapVector current;
    ASSERT_EQ(EC_OK, meta_indexer_->GetLocations(request_context_.get(), keys, current).ec);
    EXPECT_EQ("refreshed", current[0].at("live")->cache_key_meta());
    EXPECT_EQ(CLS_DELETING, current[0].at("live")->status());
    EXPECT_EQ(0, queued->sync_calls);
    EXPECT_EQ(0, queued->full_read_calls);
    EXPECT_EQ(0, queued->maintenance_read_calls);
    EXPECT_EQ(0, queued->target_read_calls);
}

namespace {
class AdmissionPersistentBackend : public DeferredRecoveryRmwBackend {
public:
    bool Sync(const KeyTypeVec &keys) noexcept override { return DeferredRecoveryRmwBackend::Sync(keys) && sync_ok; }

    std::vector<std::vector<ErrorCode>> GetLocationsForMaintenance(RequestContext *context,
                                                                   const KeyTypeVec &keys,
                                                                   const LocationIdsPerKey &ids,
                                                                   LocationsPerKey &locations) noexcept override {
        auto results = DeferredRecoveryRmwBackend::GetLocationsForMaintenance(context, keys, ids, locations);
        if (after_read) {
            after_read();
        }
        if (malformed_read) {
            locations.clear();
        } else if (read_error != EC_OK) {
            for (auto &row : results) {
                std::fill(row.begin(), row.end(), read_error);
            }
        }
        return results;
    }

    bool sync_ok = true;
    bool malformed_read = false;
    ErrorCode read_error = EC_OK;
    std::function<void()> after_read;
};

class AdmissionHotBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties,
                                  const std::vector<ErrorCode> &previous_errors) noexcept override {
        return reject_upsert ? std::vector<ErrorCode>(keys.size(), EC_ERROR)
                             : MetaLocalBackend::Upsert(context, keys, locations, properties, previous_errors);
    }

    bool reject_upsert = false;
};
} // namespace

class CachedDeleteAdmissionTest : public MetaIndexerTest {
public:
    void SetUp() override {
        MetaIndexerTest::SetUp();
        ASSERT_EQ(EC_OK, InitIndexer(R"({
            "max_key_count":100, "mutex_shard_num":8, "batch_key_size":100,
            "meta_storage_backend_config":{"storage_type":"local"}
        })"));
        auto persistent = std::make_unique<AdmissionPersistentBackend>();
        auto hot = std::make_unique<AdmissionHotBackend>();
        persistent_ = persistent.get();
        hot_ = hot.get();
        const auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        ASSERT_EQ(EC_OK, persistent->Init("persistent", config));
        ASSERT_EQ(EC_OK, persistent->Open());
        ASSERT_EQ(EC_OK, hot->Init("hot", config));
        ASSERT_EQ(EC_OK, hot->Open());
        auto &manager = *meta_indexer_->backend_manager_;
        ASSERT_EQ(EC_OK, manager.persistent_backend_->Close());
        manager.persistent_backend_ = std::move(persistent);
        manager.cache_backend_ = std::move(hot);
        manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        auto value = std::make_shared<CacheLocation>(*MakeLocation("live", "old-uri"));
        value->set_status(CLS_SERVING);
        original_ = std::move(value);
        keys_ = {42, 43};
        while (meta_indexer_->GetMutexShardIndex(keys_[0]) == meta_indexer_->GetMutexShardIndex(keys_[1])) {
            ++keys_[1];
        }
        CacheLocationMapVector locations{{{"live", original_}}, {{"live", original_}}};
        PropertyMapVector properties(2);
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys_, locations, properties).ec);
    }

    KeyType SameShardPeer() const {
        KeyType other = keys_[1] + 1;
        while (meta_indexer_->GetMutexShardIndex(other) != meta_indexer_->GetMutexShardIndex(keys_[0])) {
            ++other;
        }
        return other;
    }

    void PutOriginal(KeyType key) {
        CacheLocationMapVector locations{{{"live", original_}}};
        PropertyMapVector properties(1);
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, locations, properties).ec);
    }

    // Probe from another thread: try_lock on a mutex owned by this thread
    // would be undefined. No sleeps or wall-clock performance thresholds.
    bool ShardsAreUnlocked() {
        bool unlocked = true;
        std::thread probe([&] {
            for (const auto key : keys_) {
                auto &mutex = *meta_indexer_->mutex_shards_[meta_indexer_->GetMutexShardIndex(key)];
                if (mutex.try_lock()) {
                    mutex.unlock();
                } else {
                    unlocked = false;
                }
            }
        });
        probe.join();
        return unlocked;
    }

    LocationResult Admit(const KeyVector &keys) {
        return meta_indexer_->ReadModifyWriteLocation(
            request_context_.get(),
            keys,
            LocationIdsPerKey(keys.size(), {"live"}),
            [this](const std::vector<ErrorCode> &codes,
                   const LocationIdVector &,
                   size_t,
                   CacheLocationVector &locations,
                   PropertyMap &) -> LocationModifierResult {
                ++modifier_calls_;
                if (codes[0] != EC_OK) {
                    return {MA_FAIL, codes};
                }
                auto deleting = std::make_shared<CacheLocation>(*locations[0]);
                deleting->set_status(CLS_DELETING);
                locations[0] = std::move(deleting);
                return {MA_OK, {EC_OK}};
            },
            true,
            false,
            LocationDeleteCheck::kAdmission);
    }

    CacheLocationConstPtr HotValue(KeyType key) {
        CacheLocationMapVector values;
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, hot_->GetLocations(nullptr, {key}, values));
        return values[0].at("live");
    }

    AdmissionPersistentBackend *persistent_ = nullptr;
    AdmissionHotBackend *hot_ = nullptr;
    CacheLocationConstPtr original_;
    KeyVector keys_;
    int modifier_calls_ = 0;
};

TEST_F(CachedDeleteAdmissionTest, WaitAndPrimaryReadReleaseAllIndexShards) {
    persistent_->on_sync = [this] { EXPECT_TRUE(ShardsAreUnlocked()); };
    persistent_->after_read = [this] { EXPECT_TRUE(ShardsAreUnlocked()); };
    const auto result = Admit(keys_);
    EXPECT_EQ(EC_OK, result.ec);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}, {EC_OK}}), result.per_location_error_codes);
    EXPECT_EQ(1, persistent_->sync_calls);
    EXPECT_EQ(1, persistent_->maintenance_read_calls);
    EXPECT_EQ(2, modifier_calls_);
    EXPECT_EQ(CLS_DELETING, HotValue(keys_[0])->status());
    // Admission is still enqueue acceptance, not a durability claim. The
    // executor must retain its trailing Sync before releasing physical data.
    EXPECT_EQ(1u, persistent_->pending.size());
    CacheLocationMapVector stored;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), persistent_->GetLocations(nullptr, keys_, stored));
    EXPECT_EQ(CLS_SERVING, stored[0].at("live")->status());
    persistent_->on_sync = [this] { persistent_->Drain(); };
    ASSERT_TRUE(meta_indexer_->Sync(keys_));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), persistent_->GetLocations(nullptr, keys_, stored));
    EXPECT_EQ(CLS_DELETING, stored[0].at("live")->status());
}

TEST_F(CachedDeleteAdmissionTest, PendingSwapMustStillMatchHotViewAfterDrain) {
    const auto replacement = MakeLocation("live", "replacement-uri");
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent_->Upsert(nullptr, {keys_[0]}, {{{"live", replacement}}}, {{}}));
    persistent_->on_sync = [this] { persistent_->Drain(); };
    const auto result = Admit({keys_[0]});
    EXPECT_EQ(EC_ERROR, result.ec);
    EXPECT_EQ(std::vector<ErrorCode>{EC_MISMATCH}, result.per_location_error_codes[0]);
    EXPECT_EQ(1u, result.admission_failures.target_mismatch);
    EXPECT_EQ(0u, result.admission_failures.key_conflict);
    EXPECT_EQ(CLS_SERVING, HotValue(keys_[0])->status());
    EXPECT_TRUE(persistent_->pending.empty());
}

TEST_F(CachedDeleteAdmissionTest, WriteDuringSyncInvalidatesOnlyItsKeyEvenWhenValueIsUnchanged) {
    const auto peer = SameShardPeer();
    PutOriginal(peer);
    persistent_->on_sync = [this] {
        ASSERT_TRUE(ShardsAreUnlocked());
        PutOriginal(keys_[0]);
    };
    const auto result = Admit({keys_[1], peer, keys_[0]});
    EXPECT_EQ(EC_PARTIAL_OK, result.ec);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}, {EC_OK}, {EC_MISMATCH}}), result.per_location_error_codes);
    EXPECT_EQ(1u, result.admission_failures.key_conflict);
    EXPECT_EQ(0u, result.admission_failures.target_mismatch);
    EXPECT_EQ(2, modifier_calls_);
    EXPECT_EQ(CLS_SERVING, HotValue(keys_[0])->status());
    EXPECT_EQ(CLS_DELETING, HotValue(peer)->status());
    EXPECT_EQ(CLS_DELETING, HotValue(keys_[1])->status());
}

TEST_F(CachedDeleteAdmissionTest, SameShardWriteToAnotherKeyDoesNotRequireRetry) {
    const auto other = SameShardPeer();
    persistent_->on_sync = [this, other] {
        ASSERT_TRUE(ShardsAreUnlocked());
        PutOriginal(other);
    };
    const auto result = Admit({keys_[0]});
    EXPECT_EQ(EC_OK, result.ec);
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, result.per_location_error_codes[0]);
    EXPECT_EQ(0u, result.admission_failures.key_conflict);
    EXPECT_EQ(1, persistent_->sync_calls);
    EXPECT_EQ(1, persistent_->maintenance_read_calls);
    EXPECT_EQ(1, modifier_calls_);
    EXPECT_EQ(CLS_DELETING, HotValue(keys_[0])->status());
    EXPECT_EQ(CLS_SERVING, HotValue(other)->status());
}

TEST_F(CachedDeleteAdmissionTest, SameKeyWriteInvalidatesBothOverlappingAdmissions) {
    // Hold the first snapshot open until the second observes the same write.
    persistent_->on_sync = [this] {
        ASSERT_TRUE(ShardsAreUnlocked());
        if (persistent_->sync_calls == 1) {
            const auto inner = Admit({keys_[0]});
            EXPECT_EQ(EC_ERROR, inner.ec);
            EXPECT_EQ(1u, inner.admission_failures.key_conflict);
        } else {
            PutOriginal(keys_[0]);
        }
    };
    const auto outer = Admit({keys_[0]});
    EXPECT_EQ(EC_ERROR, outer.ec);
    EXPECT_EQ(1u, outer.admission_failures.key_conflict);
    EXPECT_EQ(2, persistent_->sync_calls);
    EXPECT_EQ(0, modifier_calls_);
    EXPECT_TRUE(persistent_->pending.empty());
    EXPECT_EQ(CLS_SERVING, HotValue(keys_[0])->status());

    persistent_->on_sync = nullptr;
    EXPECT_EQ(EC_OK, Admit({keys_[0]}).ec);
    EXPECT_EQ(1, modifier_calls_);
}

TEST_F(CachedDeleteAdmissionTest, AcceptedWriteWithFailedHotUpdateInvalidatesPrimarySnapshot) {
    persistent_->after_read = [this] {
        const bool unlocked = ShardsAreUnlocked();
        EXPECT_TRUE(unlocked);
        if (!unlocked) {
            return;
        }
        hot_->reject_upsert = true;
        const auto result = meta_indexer_->ReadModifyWriteLocation(
            request_context_.get(),
            {keys_[0]},
            {{"live"}},
            [](const std::vector<ErrorCode> &codes,
               const LocationIdVector &,
               size_t,
               CacheLocationVector &locations,
               PropertyMap &) -> LocationModifierResult {
                auto changed = std::make_shared<CacheLocation>(*locations[0]);
                changed->set_cache_key_meta("accepted-only-in-persistent-queue");
                locations[0] = std::move(changed);
                return {MA_OK, codes};
            },
            true,
            false);
        EXPECT_EQ(EC_ERROR, result.ec);
        hot_->reject_upsert = false;
    };
    const auto result = Admit({keys_[0]});
    EXPECT_EQ(EC_ERROR, result.ec);
    EXPECT_EQ(std::vector<ErrorCode>{EC_MISMATCH}, result.per_location_error_codes[0]);
    EXPECT_EQ(1u, result.admission_failures.key_conflict);
    EXPECT_EQ(0, modifier_calls_);
    EXPECT_EQ(1u, persistent_->pending.size());
    EXPECT_TRUE(HotValue(keys_[0])->Equals(*original_));
}

TEST_F(CachedDeleteAdmissionTest, SyncTimeoutDoesNotReadOrModifyLocations) {
    persistent_->sync_ok = false;
    const auto result = Admit(keys_);
    EXPECT_EQ(EC_ERROR, result.ec);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_TIMEOUT}, {EC_TIMEOUT}}), result.per_location_error_codes);
    EXPECT_EQ(2u, result.admission_failures.pre_sync);
    EXPECT_EQ(0u, result.admission_failures.primary_read);
    EXPECT_EQ(0, persistent_->maintenance_read_calls);
    EXPECT_EQ(0, modifier_calls_);
    EXPECT_TRUE(persistent_->pending.empty());
    persistent_->sync_ok = true;
    PutOriginal(keys_[0]);
    EXPECT_EQ(EC_OK, Admit(keys_).ec);
}

TEST_F(CachedDeleteAdmissionTest, InvalidPrimaryReadCannotAdmitDelete) {
    for (const bool malformed : {false, true}) {
        persistent_->malformed_read = malformed;
        persistent_->read_error = EC_ERROR;
        const auto result = Admit(keys_);
        EXPECT_EQ(EC_ERROR, result.ec);
        EXPECT_EQ(2u, result.admission_failures.primary_read);
        EXPECT_EQ(0u, result.admission_failures.target_mismatch);
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{malformed ? EC_MISMATCH : EC_ERROR},
                                                       {malformed ? EC_MISMATCH : EC_ERROR}}),
                  result.per_location_error_codes);
        EXPECT_TRUE(persistent_->pending.empty());
        EXPECT_EQ(CLS_SERVING, HotValue(keys_[0])->status());
    }
}

TEST_F(CachedDeleteAdmissionTest, RecoveryRetainsSerializedAdmission) {
    meta_indexer_->backend_manager_->recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    persistent_->on_sync = [this] { EXPECT_FALSE(ShardsAreUnlocked()); };
    persistent_->after_read = [this] { EXPECT_FALSE(ShardsAreUnlocked()); };
    EXPECT_EQ(EC_OK, Admit(keys_).ec);
}

TEST_F(CachedDeleteAdmissionTest, PersistentOnlyRetainsSerializedAdmission) {
    meta_indexer_->backend_manager_->cache_backend_.reset();
    persistent_->on_sync = [this] { EXPECT_FALSE(ShardsAreUnlocked()); };
    EXPECT_EQ(EC_OK, Admit(keys_).ec);
    EXPECT_EQ(1, persistent_->sync_calls);
    EXPECT_EQ(0, persistent_->maintenance_read_calls);
    EXPECT_EQ(1, persistent_->target_read_calls);
}

TEST_F(CachedDeleteAdmissionTest, MemoryPrimaryDoesNotAddPersistentPreReadWaits) {
    meta_indexer_->backend_manager_->memory_primary_ = true;
    EXPECT_EQ(EC_OK, Admit(keys_).ec);
    EXPECT_EQ(0, persistent_->sync_calls);
    EXPECT_EQ(0, persistent_->maintenance_read_calls);
    EXPECT_EQ(CLS_DELETING, HotValue(keys_[0])->status());
}

TEST_F(MetaIndexerTest, TestProcessErrorCodesRejectsAbnormalResultCount) {
    const KeyVector keys = {11, 22, 33};

    MetaIndexer::Result short_result(keys.size());
    EXPECT_EQ(3, meta_indexer_->ProcessErrorCodes("trace", {EC_OK}, {}, keys, "test_short_result", short_result));
    EXPECT_EQ(EC_MISMATCH, short_result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH, EC_MISMATCH, EC_MISMATCH}), short_result.error_codes);

    MetaIndexer::Result long_result(keys.size());
    EXPECT_EQ(3,
              meta_indexer_->ProcessErrorCodes(
                  "trace", {EC_OK, EC_OK, EC_OK, EC_OK}, {}, keys, "test_long_result", long_result));
    EXPECT_EQ(EC_MISMATCH, long_result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH, EC_MISMATCH, EC_MISMATCH}), long_result.error_codes);
}

TEST_F(MetaIndexerTest, TestTrimResiduesContinuesAfterEmptyPersistentPage) {
    const std::string config = R"({
        "max_key_count" : 100, "mutex_shard_num" : 8,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config));

    auto backend_config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    auto persistent = std::make_unique<PagedTrimBackend>();
    auto *persistent_raw = persistent.get();
    auto cache = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, persistent->Init("test", backend_config));
    ASSERT_EQ(EC_OK, persistent->Open());
    ASSERT_EQ(EC_OK, cache->Init("test", backend_config));
    ASSERT_EQ(EC_OK, cache->Open());

    KeyVector keys{11, 22};
    CacheLocationMapVector locations(2);
    locations[0].emplace("loc_11", MakeLocation("loc_11", "uri_11"));
    locations[1].emplace("loc_22", MakeLocation("loc_22", "uri_22"));
    PropertyMapVector properties(2);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), persistent->Put(nullptr, keys, locations, properties));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, cache->Put(nullptr, {11}, {locations[0]}, PropertyMapVector(1)));

    auto &manager = *meta_indexer_->backend_manager_;
    manager.persistent_backend_ = std::move(persistent);
    manager.cache_backend_ = std::move(cache);
    manager.memory_primary_ = true;
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    EXPECT_EQ(EC_OK, meta_indexer_->TrimResidues(request_context_.get(), 1));
    EXPECT_EQ(0, persistent_raw->list_count);

    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    persistent_raw->sync_result = false;
    EXPECT_EQ(EC_ERROR, meta_indexer_->TrimResidues(request_context_.get(), 1));
    EXPECT_EQ(2, persistent_raw->list_count);
    EXPECT_EQ(KeyVector{22}, persistent_raw->force_deleted_keys);
    EXPECT_EQ(KeyVector{22}, persistent_raw->synced_keys);

    persistent_raw->sync_result = true;
    EXPECT_EQ(EC_OK, meta_indexer_->TrimResidues(request_context_.get(), 1));
    EXPECT_EQ(3, persistent_raw->list_count);
    EXPECT_EQ(KeyVector{22}, persistent_raw->force_deleted_keys);
    EXPECT_EQ(KeyVector{22}, persistent_raw->synced_keys);

    std::vector<bool> exists;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), persistent_raw->Exists(nullptr, keys, exists));
    EXPECT_EQ((std::vector<bool>{true, false}), exists);
}

TEST_F(MetaIndexerTest, TestTrimResiduesSyncsOncePerPersistentPage) {
    const std::string config = R"({
        "max_key_count" : 100, "mutex_shard_num" : 8, "batch_key_size" : 1,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config));

    auto backend_config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    auto persistent = std::make_unique<PagedTrimBackend>();
    auto *persistent_raw = persistent.get();
    auto cache = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, persistent->Init("test", backend_config));
    ASSERT_EQ(EC_OK, persistent->Open());
    ASSERT_EQ(EC_OK, cache->Init("test", backend_config));
    ASSERT_EQ(EC_OK, cache->Open());

    KeyVector keys{11, 22};
    CacheLocationMapVector locations(2);
    locations[0].emplace("loc_11", MakeLocation("loc_11", "uri_11"));
    locations[1].emplace("loc_22", MakeLocation("loc_22", "uri_22"));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), persistent->Put(nullptr, keys, locations, PropertyMapVector(2)));

    auto &manager = *meta_indexer_->backend_manager_;
    manager.persistent_backend_ = std::move(persistent);
    manager.cache_backend_ = std::move(cache);
    manager.memory_primary_ = true;
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);

    EXPECT_EQ(EC_OK, meta_indexer_->TrimResidues(request_context_.get(), 2));
    EXPECT_EQ(1, persistent_raw->sync_count);
    EXPECT_THAT(persistent_raw->synced_keys, UnorderedElementsAre(11, 22));
}

TEST_F(MetaIndexerTest, TestParallelLocalLocationValuesMatchSerialAndPreserveErrors) {
    constexpr std::size_t kKeyCount = 1024;
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 32));
    const std::string config_str = R"({
        "max_key_count" : 2048,
        "mutex_shard_num" : 64,
        "batch_key_size" : 128,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    KVData data;
    MakeKVData(0, kKeyCount, data);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), data.keys, data.location_maps, data.properties).ec);

    KeyVector query_keys = data.keys;
    constexpr std::size_t kMissingIndex = 333;
    query_keys[kMissingIndex] = 100000;
    LocationsPerKey parallel_values;
    const auto parallel_result = meta_indexer_->GetLocationValues(request_context_.get(), query_keys, parallel_values);
    ASSERT_EQ(EC_PARTIAL_OK, parallel_result.ec);
    ASSERT_EQ(kKeyCount, parallel_result.error_codes.size());
    ASSERT_EQ(kKeyCount, parallel_values.size());
    for (std::size_t i = 0; i < kKeyCount; ++i) {
        if (i == kMissingIndex) {
            EXPECT_EQ(EC_NOENT, parallel_result.error_codes[i]);
            EXPECT_TRUE(parallel_values[i].empty());
            continue;
        }
        EXPECT_EQ(EC_OK, parallel_result.error_codes[i]) << "index=" << i;
        ASSERT_EQ(1u, parallel_values[i].size()) << "index=" << i;
        ASSERT_TRUE(parallel_values[i].front());
        EXPECT_EQ("loc_" + std::to_string(query_keys[i]), parallel_values[i].front()->id());
    }

    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 1, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 1));
    LocationsPerKey serial_values;
    const auto serial_result = meta_indexer_->GetLocationValues(request_context_.get(), query_keys, serial_values);
    EXPECT_EQ(parallel_result.ec, serial_result.ec);
    EXPECT_EQ(parallel_result.error_codes, serial_result.error_codes);
    ASSERT_EQ(parallel_values.size(), serial_values.size());
    for (std::size_t i = 0; i < parallel_values.size(); ++i) {
        ASSERT_EQ(parallel_values[i].size(), serial_values[i].size()) << "index=" << i;
        for (std::size_t j = 0; j < parallel_values[i].size(); ++j) {
            ASSERT_TRUE(serial_values[i][j]);
            EXPECT_EQ(parallel_values[i][j]->id(), serial_values[i][j]->id()) << "index=" << i;
        }
    }
}

TEST_F(MetaIndexerTest, TestCompactReadsPreserveResultsAndVisitorErrors) {
    const std::string config = R"({
        "max_key_count" : 100, "mutex_shard_num" : 8, "batch_key_size" : 1,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config));
    KVData data;
    MakeKVData(1, 4, data);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), data.keys, data.location_maps, data.properties).ec);
    const KeyVector query{3, 999, 1, 2, 3, 2, 1};
    for (const size_t workers : {1u, 4u}) {
        meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(workers, 1, 2, 8));
        LocationsPerKey legacy;
        const MetaIndexer::Result expected = meta_indexer_->GetLocationValues(request_context_.get(), query, legacy);
        const auto verify = [&] {
            RequestContext context("compact_read");
            CompactLocationsPerKey batch;
            const MetaIndexer::Result actual = meta_indexer_->GetLocationValues(&context, query, batch);
            EXPECT_EQ(expected.ec, actual.ec);
            EXPECT_EQ(expected.error_codes, actual.error_codes);
            ASSERT_TRUE(batch.IsValid(query.size()));
            for (size_t i = 0; i < query.size(); ++i) {
                ASSERT_EQ(legacy[i].size(), batch[i].size()) << i;
                if (legacy[i].empty()) {
                    continue;
                }
                const CacheLocationConstPtr &location = *batch[i].begin();
                ASSERT_TRUE(location);
                EXPECT_EQ(legacy[i][0]->ToJsonString(), location->ToJsonString());
                ASSERT_EQ(1u, location->SpecCount());
                EXPECT_EQ("uri_" + std::to_string(query[i]), location->SpecUriString(0));
            }
        };
        verify();
        EXPECT_TRUE(meta_indexer_->ParallelForQuery(16, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                verify();
            }
        }));
    }
    for (const bool standard_exception : {true, false}) {
        SCOPED_TRACE(standard_exception);
        const auto visitor = [standard_exception](size_t, const CompactLocationsPerKey &batch, size_t) -> size_t {
            EXPECT_EQ(1u, batch[0].size());
            if (standard_exception) {
                throw std::runtime_error("visitor failed");
            }
            throw 1;
        };
        const MetaIndexer::PrefixLocationResult result =
            meta_indexer_->VisitLocationValuesForPrefix(request_context_.get(), data.keys, visitor);
        EXPECT_EQ(EC_ERROR, result.terminal_ec);
        EXPECT_EQ(0u, result.valid_key_count);
        EXPECT_EQ(data.keys.size(), result.read_key_count);
        EXPECT_FALSE(result.stopped_by_visitor);
    }
}

TEST_F(MetaIndexerTest, TestCompactPrefixLocationValuesStopsAtFirstMissingChunk) {
    constexpr std::size_t kKeyCount = 16384;
    constexpr std::size_t kChunkSize = 32;
    // Pure-local scans deliberately use a larger bounded metadata-read window
    // than the CPU projection chunk so LRU shard locks are amortized.
    constexpr std::size_t kLocalReadWindow = 4096;
    constexpr std::size_t kMissingIndex = 97;
    // A single worker makes the amount of speculative work deterministic. The
    // parallel case uses the same range callback and can read at most a bounded
    // number of already-claimed chunks beyond the first miss.
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 1, /*parallel_threshold*/ 64, kChunkSize, /*queue_capacity*/ 1));
    const std::string config_str = R"({
        "max_key_count" : 32768,
        "mutex_shard_num" : 64,
        "batch_key_size" : 128,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    KVData data;
    MakeKVData(0, kKeyCount, data);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), data.keys, data.location_maps, data.properties).ec);

    KeyVector query_keys = data.keys;
    query_keys[kMissingIndex] = 100000;
    std::vector<CacheLocationConstPtr> observed(kKeyCount);
    const auto visitor = [&query_keys,
                          &observed](size_t begin, const CompactLocationsPerKey &locations, size_t valid_count) {
        for (size_t i = 0; i < valid_count; ++i) {
            if (locations[i].size() == 1) {
                observed[begin + i] = *locations[i].begin();
            }
        }
        return query_keys.size();
    };
    const MetaIndexer::PrefixLocationResult prefix =
        meta_indexer_->VisitLocationValuesForPrefix(request_context_.get(), query_keys, visitor);
    EXPECT_EQ(EC_NOENT, prefix.terminal_ec);
    EXPECT_EQ(kMissingIndex, prefix.valid_key_count);
    EXPECT_EQ(kLocalReadWindow, prefix.read_key_count);
    EXPECT_FALSE(prefix.stopped_by_visitor);
    for (std::size_t i = 0; i < kMissingIndex; ++i) {
        ASSERT_TRUE(observed[i]) << "index=" << i;
        EXPECT_EQ("loc_" + std::to_string(query_keys[i]), observed[i]->id()) << "index=" << i;
    }
}

TEST_F(MetaIndexerTest, TestCompactPrefixLocationValuesHonorsVisitorStop) {
    constexpr std::size_t kKeyCount = 16384;
    constexpr std::size_t kChunkSize = 32;
    constexpr std::size_t kLocalReadWindow = 4096;
    constexpr std::size_t kVisitorStop = 97;
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 1, /*parallel_threshold*/ 64, kChunkSize, /*queue_capacity*/ 1));
    const std::string config_str = R"({
        "max_key_count" : 32768,
        "mutex_shard_num" : 64,
        "batch_key_size" : 128,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    KVData data;
    MakeKVData(0, kKeyCount, data);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), data.keys, data.location_maps, data.properties).ec);

    std::atomic<size_t> visited_key_count(0);
    const MetaIndexer::PrefixLocationResult prefix = meta_indexer_->VisitLocationValuesForPrefix(
        request_context_.get(),
        data.keys,
        [&data, &visited_key_count](size_t begin, const CompactLocationsPerKey &, size_t valid_count) {
            visited_key_count.fetch_add(valid_count, std::memory_order_relaxed);
            return begin <= kVisitorStop && kVisitorStop < begin + valid_count ? kVisitorStop : data.keys.size();
        });
    EXPECT_EQ(EC_OK, prefix.terminal_ec);
    EXPECT_EQ(kVisitorStop, prefix.valid_key_count);
    EXPECT_TRUE(prefix.stopped_by_visitor);
    EXPECT_EQ(kLocalReadWindow, prefix.read_key_count);
    EXPECT_EQ(prefix.read_key_count, visited_key_count.load(std::memory_order_relaxed));
}

TEST_F(MetaIndexerTest, TestCompactPrefixLocationValuesReturnsEveryAllHitKey) {
    constexpr std::size_t kKeyCount = 1024;
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 32));
    const std::string config_str = R"({
        "max_key_count" : 2048,
        "mutex_shard_num" : 64,
        "batch_key_size" : 128,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    KVData data;
    MakeKVData(0, kKeyCount, data);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), data.keys, data.location_maps, data.properties).ec);

    std::vector<CacheLocationConstPtr> observed(kKeyCount);
    const auto visitor = [&data, &observed](size_t begin, const CompactLocationsPerKey &locations, size_t valid_count) {
        for (size_t i = 0; i < valid_count; ++i) {
            if (locations[i].size() == 1) {
                observed[begin + i] = *locations[i].begin();
            }
        }
        return data.keys.size();
    };
    const MetaIndexer::PrefixLocationResult prefix =
        meta_indexer_->VisitLocationValuesForPrefix(request_context_.get(), data.keys, visitor);
    EXPECT_EQ(EC_OK, prefix.terminal_ec);
    EXPECT_EQ(kKeyCount, prefix.valid_key_count);
    EXPECT_EQ(kKeyCount, prefix.read_key_count);
    EXPECT_FALSE(prefix.stopped_by_visitor);
    for (std::size_t i = 0; i < observed.size(); ++i) {
        ASSERT_TRUE(observed[i]) << "index=" << i;
        EXPECT_EQ("loc_" + std::to_string(data.keys[i]), observed[i]->id()) << "index=" << i;
    }
}

TEST_F(MetaIndexerTest, TestCompactPrefixLocationValuesClampsOversizedConfiguredChunk) {
    constexpr std::size_t kKeyCount = 5000;
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4,
        /*parallel_threshold*/ 1,
        /*chunk_size*/ std::numeric_limits<std::size_t>::max(),
        /*queue_capacity*/ 4));
    const std::string config_str = R"({
        "max_key_count" : 8192,
        "mutex_shard_num" : 64,
        "batch_key_size" : 128,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    KVData data;
    MakeKVData(0, kKeyCount, data);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), data.keys, data.location_maps, data.properties).ec);

    std::vector<size_t> chunk_begins;
    const MetaIndexer::PrefixLocationResult prefix = meta_indexer_->VisitLocationValuesForPrefix(
        request_context_.get(),
        data.keys,
        [&data, &chunk_begins](size_t begin, const CompactLocationsPerKey &locations, size_t valid_count) {
            chunk_begins.push_back(begin);
            EXPECT_EQ(valid_count, locations.size());
            return data.keys.size();
        });
    EXPECT_EQ(EC_OK, prefix.terminal_ec);
    EXPECT_EQ(kKeyCount, prefix.valid_key_count);
    EXPECT_EQ(kKeyCount, prefix.read_key_count);
    EXPECT_EQ((std::vector<size_t>{0, 4096}), chunk_begins);
}

TEST_F(MetaIndexerTest, TestCompactPrefixGetIoMetricExcludesPipelinedVisitorTime) {
    constexpr std::size_t kKeyCount = 5000;
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 1, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 1));
    const std::string config_str = R"({
        "max_key_count" : 8192,
        "mutex_shard_num" : 64,
        "batch_key_size" : 128,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    KVData data;
    MakeKVData(0, kKeyCount, data);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), data.keys, data.location_maps, data.properties).ec);

    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto metrics_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry);
    ASSERT_TRUE(metrics_collector->Init());
    RequestContext metrics_context("prefix_metric_test", metrics_collector);
    size_t visitor_calls = 0;
    const auto begin = std::chrono::steady_clock::now();
    const MetaIndexer::PrefixLocationResult prefix = meta_indexer_->VisitLocationValuesForPrefix(
        &metrics_context, data.keys, [&data, &visitor_calls](size_t, const CompactLocationsPerKey &, size_t) {
            ++visitor_calls;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            return data.keys.size();
        });
    const auto elapsed_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - begin).count();

    EXPECT_EQ(EC_OK, prefix.terminal_ec);
    EXPECT_EQ(2u, visitor_calls);
    const auto backend_wall_us = metrics_collector->get_meta_indexer_get_io_time_us_metrics();
    EXPECT_GT(backend_wall_us, 0);
    EXPECT_GE(elapsed_us - static_cast<int64_t>(backend_wall_us), 30000);
}

TEST_F(MetaIndexerTest, TestRmwLockHoldMetricAccumulatesAcrossBatches) {
    const std::string config_str = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,
        "batch_key_size" : 1,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    KeyVector keys = {0};
    for (KeyType key = 1; key < 100; ++key) {
        if (meta_indexer_->GetMutexShardIndex(key) != meta_indexer_->GetMutexShardIndex(keys.front())) {
            keys.push_back(key);
            break;
        }
    }
    ASSERT_EQ(2u, keys.size());

    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto metrics_collector = std::make_shared<ServiceMetricsCollector>(metrics_registry);
    ASSERT_TRUE(metrics_collector->Init());
    RequestContext metrics_context("rmw_lock_hold_metric_test", metrics_collector);
    size_t modifier_calls = 0;
    const auto result = meta_indexer_->ReadModifyWriteBlock(
        &metrics_context,
        keys,
        [&modifier_calls](const LocationIdVector &, ErrorCode, size_t, PropertyMap &, CacheLocationMap &) {
            ++modifier_calls;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            return ModifierResult{MA_SKIP, EC_OK};
        });

    EXPECT_EQ(EC_OK, result.ec);
    EXPECT_EQ(2u, modifier_calls);
    EXPECT_GE(metrics_collector->get_meta_indexer_lock_hold_time_us_metrics(), 3000.);
}

TEST_F(MetaIndexerTest, TestCompactPrefixLocationValuesRejectsMalformedShape) {
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4, /*parallel_threshold*/ 2, /*chunk_size*/ 2, /*queue_capacity*/ 4));
    const std::string config_str = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    auto malformed = std::make_unique<MalformedLocationReadBackend>();
    auto backend_config = std::make_shared<MetaStorageBackendConfig>();
    ASSERT_EQ(EC_OK, malformed->Init("test", backend_config));
    ASSERT_EQ(EC_OK, malformed->Open());
    malformed->SetShape(MalformedLocationReadBackend::Shape::kShortOuter);
    ASSERT_EQ(EC_OK, meta_indexer_->backend_manager_->persistent_backend_->Close());
    meta_indexer_->backend_manager_->persistent_backend_ = std::move(malformed);
    meta_indexer_->backend_manager_->cache_backend_.reset();

    const KeyVector keys{1, 2, 3, 4};
    std::atomic<size_t> visitor_calls(0);
    const MetaIndexer::PrefixLocationResult prefix = meta_indexer_->VisitLocationValuesForPrefix(
        request_context_.get(), keys, [&visitor_calls, &keys](size_t, const CompactLocationsPerKey &, size_t) {
            visitor_calls.fetch_add(1, std::memory_order_relaxed);
            return keys.size();
        });
    EXPECT_EQ(EC_MISMATCH, prefix.terminal_ec);
    EXPECT_EQ(0u, prefix.valid_key_count);
    EXPECT_EQ(0u, visitor_calls.load(std::memory_order_relaxed));
}

TEST_F(MetaIndexerTest, TestReadModifyWriteLocationRejectsMalformedBackendResultShapes) {
    const std::string config_str = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    auto malformed = std::make_unique<MalformedLocationReadBackend>();
    auto backend_config = std::make_shared<MetaStorageBackendConfig>();
    ASSERT_EQ(EC_OK, malformed->Init("test", backend_config));
    ASSERT_EQ(EC_OK, malformed->Open());
    auto *malformed_raw = malformed.get();
    ASSERT_EQ(EC_OK, meta_indexer_->backend_manager_->persistent_backend_->Close());
    meta_indexer_->backend_manager_->persistent_backend_ = std::move(malformed);
    meta_indexer_->backend_manager_->cache_backend_.reset();

    const KeyVector keys{123};
    const LocationIdsPerKey location_ids{{"loc"}};
    size_t modifier_calls = 0;
    std::vector<ErrorCode> last_modifier_get_ecs;
    const auto modifier = [&modifier_calls, &last_modifier_get_ecs](const std::vector<ErrorCode> &get_ecs,
                                                                    const LocationIdVector &ids,
                                                                    size_t,
                                                                    CacheLocationVector &locs,
                                                                    PropertyMap &) {
        ++modifier_calls;
        EXPECT_EQ(ids.size(), get_ecs.size());
        EXPECT_EQ(ids.size(), locs.size());
        for (size_t idx = 0; idx < ids.size() && idx < get_ecs.size() && idx < locs.size(); ++idx) {
            if (get_ecs[idx] == EC_OK) {
                EXPECT_NE(nullptr, locs[idx]);
                if (locs[idx]) {
                    EXPECT_EQ(ids[idx], locs[idx]->id());
                }
            }
        }
        last_modifier_get_ecs = get_ecs;
        return LocationModifierResult{ModifierAction::MA_SKIP, std::vector<ErrorCode>(ids.size(), EC_OK)};
    };

    auto result =
        meta_indexer_->ReadModifyWriteLocation(request_context_.get(), keys, location_ids, modifier, true, false);
    EXPECT_EQ(EC_ERROR, result.ec);
    ASSERT_EQ(1u, result.per_location_error_codes.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), result.per_location_error_codes[0]);
    EXPECT_EQ(0u, modifier_calls);

    malformed_raw->SetShape(MalformedLocationReadBackend::Shape::kShortInner);
    result = meta_indexer_->ReadModifyWriteLocation(request_context_.get(), keys, location_ids, modifier, true, false);
    EXPECT_EQ(EC_ERROR, result.ec);
    ASSERT_EQ(1u, result.per_location_error_codes.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), result.per_location_error_codes[0]);
    EXPECT_EQ(0u, modifier_calls);

    malformed_raw->SetShape(MalformedLocationReadBackend::Shape::kNullValueWithOk);
    result = meta_indexer_->ReadModifyWriteLocation(request_context_.get(), keys, location_ids, modifier, true, false);
    EXPECT_EQ(EC_ERROR, result.ec);
    ASSERT_EQ(1u, result.per_location_error_codes.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), result.per_location_error_codes[0]);
    EXPECT_EQ(1u, modifier_calls);
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), last_modifier_get_ecs);

    const auto rewrite_result =
        meta_indexer_->RewriteExistingLocations(request_context_.get(), keys, location_ids, modifier);
    EXPECT_EQ(EC_ERROR, rewrite_result.ec);
    ASSERT_EQ(1u, rewrite_result.per_location_error_codes.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), rewrite_result.per_location_error_codes[0]);
    EXPECT_EQ(1u, modifier_calls);

    LocationsPerKey locations;
    auto get_result = meta_indexer_->GetLocations(request_context_.get(), keys, location_ids, locations);
    EXPECT_EQ(EC_ERROR, get_result.ec);
    ASSERT_EQ(1u, get_result.per_location_error_codes.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), get_result.per_location_error_codes[0]);
    ASSERT_EQ(1u, locations.size());
    ASSERT_EQ(1u, locations[0].size());
    EXPECT_FALSE(locations[0][0]);

    CacheLocationMapVector location_maps;
    const auto get_all_result = meta_indexer_->GetLocations(request_context_.get(), keys, location_maps);
    EXPECT_EQ(EC_ERROR, get_all_result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), get_all_result.error_codes);
    ASSERT_EQ(1u, location_maps.size());
    EXPECT_TRUE(location_maps[0].empty());

    malformed_raw->SetShape(MalformedLocationReadBackend::Shape::kShortOuter);
    LocationsPerKey location_values;
    const KeyVector two_keys{123, 124};
    const auto get_values_result = meta_indexer_->GetLocationValues(request_context_.get(), two_keys, location_values);
    EXPECT_EQ(EC_ERROR, get_values_result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH, EC_MISMATCH}), get_values_result.error_codes);
    ASSERT_EQ(2u, location_values.size());
    EXPECT_TRUE(location_values[0].empty());
    EXPECT_TRUE(location_values[1].empty());
}

TEST_F(MetaIndexerTest, TestReadModifyWriteLocationPreservesPartialModifierResult) {
    const std::string config_str = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));

    const KeyVector keys{124};
    const LocationIdsPerKey location_ids{{"good", "bad"}};
    EXPECT_EQ(EC_BADARGS,
              meta_indexer_->ReadModifyWriteLocation(request_context_.get(), keys, location_ids, {}, true, false).ec);
    const auto shrink = [](const std::vector<ErrorCode> &,
                           const LocationIdVector &,
                           size_t,
                           CacheLocationVector &locations,
                           PropertyMap &) {
        locations.clear();
        return LocationModifierResult{MA_OK, {EC_OK, EC_OK}};
    };
    const auto invalid =
        meta_indexer_->ReadModifyWriteLocation(request_context_.get(), keys, location_ids, shrink, true, false);
    EXPECT_EQ(EC_ERROR, invalid.ec);
    ASSERT_EQ(1u, invalid.per_location_error_codes.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), invalid.per_location_error_codes[0]);

    const auto modifier = [](const std::vector<ErrorCode> &get_ecs,
                             const LocationIdVector &ids,
                             size_t,
                             CacheLocationVector &locations,
                             PropertyMap &) {
        EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT}), get_ecs);
        auto good = std::make_shared<CacheLocation>();
        good->set_id(ids[0]);
        good->set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        good->set_status(CLS_SERVING);
        locations[0] = std::move(good);
        return LocationModifierResult{MA_OK, {EC_OK, EC_BADARGS}};
    };

    const auto result =
        meta_indexer_->ReadModifyWriteLocation(request_context_.get(), keys, location_ids, modifier, true, false);
    // The RMW itself succeeded. A per-location validation failure is surfaced
    // in the aligned result without turning the whole batch into an
    // infrastructure failure.
    EXPECT_EQ(EC_OK, result.ec);
    ASSERT_EQ(1u, result.per_location_error_codes.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_BADARGS}), result.per_location_error_codes[0]);

    LocationsPerKey stored_locations;
    const auto get_result = meta_indexer_->GetLocations(request_context_.get(), keys, location_ids, stored_locations);
    EXPECT_EQ(EC_PARTIAL_OK, get_result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}), get_result.per_location_error_codes[0]);
    ASSERT_TRUE(stored_locations[0][0]);
    EXPECT_EQ("good", stored_locations[0][0]->id());
    EXPECT_FALSE(stored_locations[0][1]);
}

TEST_F(MetaIndexerTest, TestRecoverGcAllowsOnlineRmwRecreationBeforeDeleteConsumption) {
    for (const bool memory_primary : {false, true}) {
        for (const bool block_rmw : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "memory_primary=" << memory_primary << " block_rmw=" << block_rmw);
            meta_indexer_ = std::make_shared<MetaIndexer>();
            ASSERT_EQ(EC_OK, InitIndexer(R"({
                "max_key_count":100, "mutex_shard_num":8,
                "meta_storage_backend_config":{"storage_type":"local"}
            })"));
            auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
            auto persistent = std::make_unique<DeferredRecoveryRmwBackend>();
            auto *queued = persistent.get();
            auto hot = std::make_unique<MetaLocalBackend>();
            ASSERT_EQ(EC_OK, persistent->Init("test", config));
            ASSERT_EQ(EC_OK, persistent->Open());
            ASSERT_EQ(EC_OK, hot->Init("test", config));
            ASSERT_EQ(EC_OK, hot->Open());
            const KeyVector keys{42};
            const CacheLocationMapVector old_locations{{{"L1", MakeLocation("L1", "old_uri")}}};
            const PropertyMapVector properties(1);
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Put(nullptr, keys, old_locations, properties));
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, hot->Put(nullptr, keys, old_locations, properties));
            auto &manager = *meta_indexer_->backend_manager_;
            manager.persistent_backend_ = std::move(persistent);
            manager.cache_backend_ = std::move(hot);
            manager.memory_primary_ = memory_primary;
            manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
            meta_indexer_->key_count_.store(1);

            const auto remove = [](const std::vector<ErrorCode> &ecs,
                                   const LocationIdVector &,
                                   size_t,
                                   CacheLocationVector &,
                                   PropertyMap &) -> LocationModifierResult {
                EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, ecs);
                return {MA_DELETE, {EC_OK}};
            };
            ASSERT_EQ(EC_OK,
                      meta_indexer_
                          ->ReadModifyWriteLocationsForMaintenance(request_context_.get(), keys, {{"L1"}}, remove, true)
                          .ec);
            ASSERT_EQ(0u, meta_indexer_->GetKeyCount());
            ASSERT_EQ(1u, queued->pending.size());
            ASSERT_EQ(0, queued->sync_calls);

            if (block_rmw) {
                const auto add = [](const LocationIdVector &existing,
                                    ErrorCode ec,
                                    size_t,
                                    PropertyMap &,
                                    CacheLocationMap &locations) -> ModifierResult {
                    EXPECT_EQ(EC_NOENT, ec);
                    EXPECT_TRUE(existing.empty());
                    locations.emplace("L2", MakeLocation("L2", "new_uri"));
                    return {MA_OK, EC_OK};
                };
                ASSERT_EQ(EC_OK, meta_indexer_->ReadModifyWriteBlock(request_context_.get(), keys, add).ec);
            } else {
                const auto add = [](const std::vector<ErrorCode> &ecs,
                                    const LocationIdVector &,
                                    size_t,
                                    CacheLocationVector &locations,
                                    PropertyMap &) -> LocationModifierResult {
                    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, ecs);
                    EXPECT_EQ(nullptr, locations[0]);
                    locations[0] = MakeLocation("L2", "new_uri");
                    return {MA_OK, {EC_OK}};
                };
                ASSERT_EQ(
                    EC_OK,
                    meta_indexer_->ReadModifyWriteTargetLocations(request_context_.get(), keys, {{"L2"}}, add).ec);
            }
            EXPECT_EQ(1u, meta_indexer_->GetKeyCount());
            EXPECT_EQ(0, queued->sync_calls);
            ASSERT_EQ(2u, queued->pending.size());
            CacheLocationMapVector current;
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, queued->GetLocations(nullptr, keys, current));
            EXPECT_EQ(1u, current[0].count("L1")); // DEL is still unconsumed.
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.cache_backend_->GetLocations(nullptr, keys, current));
            EXPECT_EQ(1u, current[0].size());
            EXPECT_EQ(1u, current[0].count("L2"));

            queued->Drain();
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, queued->GetLocations(nullptr, keys, current));
            EXPECT_EQ(1u, current[0].size());
            EXPECT_EQ(1u, current[0].count("L2"));
            int64_t skipped_dirty_keys = 0;
            bool backfill_success = false;
            EXPECT_EQ(0,
                      manager.BackfillKeysToCache(
                          keys, old_locations, properties, {EC_OK}, 256, 33, skipped_dirty_keys, backfill_success));
            EXPECT_TRUE(backfill_success);
            EXPECT_EQ(0, skipped_dirty_keys);
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.GetLocations(nullptr, keys, current));
            EXPECT_EQ(1u, current[0].size());
            EXPECT_EQ(1u, current[0].count("L2"));
        }
    }
}

TEST_F(MetaIndexerTest, TestMaintenanceKeepsRecoverWriteRouteWhenModifierFinishesRecovery) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count":100, "mutex_shard_num":8,
        "meta_storage_backend_config":{"storage_type":"local"}
    })"));
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    auto persistent = std::make_unique<DeferredRecoveryRmwBackend>();
    auto *backend = persistent.get();
    auto hot = std::make_unique<MetaLocalBackend>();
    auto *hot_backend = hot.get();
    ASSERT_EQ(EC_OK, persistent->Init("test", config));
    ASSERT_EQ(EC_OK, persistent->Open());
    ASSERT_EQ(EC_OK, hot->Init("test", config));
    ASSERT_EQ(EC_OK, hot->Open());
    const auto target = MakeLocation("L1", "target_uri");
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Put(nullptr, {42}, {{{"L1", target}}}, PropertyMapVector(1)));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, hot->Put(nullptr, {42}, {{{"L1", target}}}, PropertyMapVector(1)));
    auto &manager = *meta_indexer_->backend_manager_;
    manager.persistent_backend_ = std::move(persistent);
    manager.cache_backend_ = std::move(hot);
    manager.memory_primary_ = true;
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    meta_indexer_->key_count_.store(1);
    bool persistent_called_before_hot = false;
    backend->on_delete = [hot_backend, &persistent_called_before_hot] {
        std::vector<bool> exists;
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, hot_backend->Exists(nullptr, {42}, exists));
        persistent_called_before_hot = exists.size() == 1 && exists[0];
    };
    const auto remove = [&manager](const std::vector<ErrorCode> &ecs,
                                   const LocationIdVector &,
                                   size_t,
                                   CacheLocationVector &,
                                   PropertyMap &) -> LocationModifierResult {
        manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        return {MA_DELETE, ecs};
    };
    ASSERT_EQ(
        EC_OK,
        meta_indexer_->ReadModifyWriteLocationsForMaintenance(request_context_.get(), {42}, {{"L1"}}, remove, true).ec);
    EXPECT_TRUE(persistent_called_before_hot);
    EXPECT_EQ(0, backend->sync_calls);
    EXPECT_EQ(0u, meta_indexer_->GetKeyCount());
    EXPECT_TRUE(manager.deleted_keys_.empty());
    backend->Drain();
    CacheLocationMapVector remaining;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, backend->GetLocations(nullptr, {42}, remaining));
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, hot_backend->GetLocations(nullptr, {42}, remaining));
}

TEST_F(MetaIndexerTest, TestCachedMaintenanceSeesOnlineUpdateWithoutDrainingRedis) {
    for (const bool memory_primary : {false, true}) {
        for (const bool recovering : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "memory_primary=" << memory_primary << " recovering=" << recovering);
            meta_indexer_ = std::make_shared<MetaIndexer>();
            ASSERT_EQ(EC_OK, InitIndexer(R"({
                "max_key_count":100, "mutex_shard_num":8,
                "meta_storage_backend_config":{"storage_type":"local"}
            })"));
            auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
            auto persistent = std::make_unique<DeferredRecoveryRmwBackend>();
            auto *queued = persistent.get();
            auto hot = std::make_unique<MetaLocalBackend>();
            ASSERT_EQ(EC_OK, persistent->Init("test", config));
            ASSERT_EQ(EC_OK, persistent->Open());
            ASSERT_EQ(EC_OK, hot->Init("test", config));
            ASSERT_EQ(EC_OK, hot->Open());
            const KeyVector keys{42};
            const auto old_location = MakeLocation("L1", "old_uri");
            const auto replacement = MakeLocation("L1", "new_uri");
            const CacheLocationMapVector old_locations{{{"L1", old_location}}};
            const PropertyMapVector properties(1);
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Put(nullptr, keys, old_locations, properties));
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, hot->Put(nullptr, keys, old_locations, properties));
            auto &manager = *meta_indexer_->backend_manager_;
            manager.persistent_backend_ = std::move(persistent);
            manager.cache_backend_ = std::move(hot);
            manager.memory_primary_ = memory_primary;
            manager.recover_state_.store(recovering ? MetaStorageBackendManager::RecoverState::kRecover
                                                    : MetaStorageBackendManager::RecoverState::kRunning);
            meta_indexer_->key_count_.store(1);

            // A successful business RMW updates hot while its Redis write is
            // still queued. GC must reject the old expected value immediately.
            BatchMetaData update;
            update.batch_keys = keys;
            update.batch_locations = {{{"L1", replacement}}};
            update.batch_properties = properties;
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Upsert(nullptr, update));
            ASSERT_EQ(1u, queued->pending.size());
            int modifier_calls = 0;
            const auto remove =
                [&modifier_calls, &old_location, &replacement](const std::vector<ErrorCode> &ecs,
                                                               const LocationIdVector &,
                                                               size_t,
                                                               CacheLocationVector &locations,
                                                               PropertyMap &) -> LocationModifierResult {
                ++modifier_calls;
                EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, ecs);
                EXPECT_EQ(replacement->ToJsonString(), locations[0]->ToJsonString());
                return {MA_DELETE,
                        {locations[0]->ToJsonString() == old_location->ToJsonString() ? EC_OK : EC_MISMATCH}};
            };
            const auto result = meta_indexer_->ReadModifyWriteLocationsForMaintenance(
                request_context_.get(), keys, {{"L1"}}, remove, true);
            EXPECT_EQ(EC_OK, result.ec);
            ASSERT_EQ(1u, result.per_location_error_codes.size());
            EXPECT_EQ(std::vector<ErrorCode>{EC_MISMATCH}, result.per_location_error_codes[0]);
            EXPECT_EQ(1, modifier_calls);
            EXPECT_EQ(0, queued->sync_calls);
            EXPECT_EQ(1u, queued->pending.size());
            EXPECT_EQ(1u, meta_indexer_->GetKeyCount());
            EXPECT_TRUE(manager.deleted_keys_.empty());

            CacheLocationMapVector current;
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.cache_backend_->GetLocations(nullptr, keys, current));
            EXPECT_EQ(replacement->ToJsonString(), current[0].at("L1")->ToJsonString());
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, queued->GetLocations(nullptr, keys, current));
            EXPECT_EQ(old_location->ToJsonString(), current[0].at("L1")->ToJsonString());
            queued->Drain();
        }
    }
}

TEST_F(MetaIndexerTest, TestSingleBackendOrdinaryGcRetainsOrdinaryTargetRead) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count":100, "mutex_shard_num":8,
        "meta_storage_backend_config":{"storage_type":"local"}
    })"));
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    auto persistent = std::make_unique<DeferredRecoveryRmwBackend>();
    auto *backend = persistent.get();
    ASSERT_EQ(EC_OK, persistent->Init("test", config));
    ASSERT_EQ(EC_OK, persistent->Open());
    const auto target = MakeLocation("L1", "target_uri");
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, persistent->Put(nullptr, {42}, {{{"L1", target}}}, PropertyMapVector(1)));
    auto &manager = *meta_indexer_->backend_manager_;
    manager.persistent_backend_ = std::move(persistent);
    manager.cache_backend_.reset();

    // Ordinary GC does not fill missing keys without a hot mirror. Keep
    // its original target read, including local access/LRU updates.
    const auto result = meta_indexer_->ReadModifyWriteLocation(
        request_context_.get(),
        {42},
        {{"L1"}},
        [target](const std::vector<ErrorCode> &ecs,
                 const LocationIdVector &,
                 size_t,
                 CacheLocationVector &locations,
                 PropertyMap &) -> LocationModifierResult {
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, ecs);
            EXPECT_EQ(target->ToJsonString(), locations[0]->ToJsonString());
            return {MA_SKIP, ecs};
        },
        true,
        true);
    EXPECT_EQ(EC_OK, result.ec);
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, result.per_location_error_codes[0]);
    EXPECT_EQ(1, backend->target_read_calls);
    EXPECT_EQ(0, backend->maintenance_read_calls);
    EXPECT_EQ(0, backend->sync_calls);
}

TEST_F(MetaIndexerTest, TestSingleBackendMaintenancePreservesQueueBarriers) {
    for (const bool drain_writes : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "drain_writes=" << drain_writes);
        meta_indexer_ = std::make_shared<MetaIndexer>();
        ASSERT_EQ(EC_OK, InitIndexer(R"({
            "max_key_count":100, "mutex_shard_num":8,
            "meta_storage_backend_config":{"storage_type":"local"}
        })"));
        auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        auto persistent = std::make_unique<DeferredRecoveryRmwBackend>();
        auto *queued = persistent.get();
        ASSERT_EQ(EC_OK, persistent->Init("test", config));
        ASSERT_EQ(EC_OK, persistent->Open());
        const auto target = MakeLocation("L1", "target_uri");
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  persistent->Put(nullptr, {42}, {{{"L1", target}}}, PropertyMapVector(1)));
        auto &manager = *meta_indexer_->backend_manager_;
        manager.persistent_backend_ = std::move(persistent);
        manager.cache_backend_.reset();
        meta_indexer_->key_count_.store(1);
        if (drain_writes) {
            queued->on_sync = [queued] { queued->Drain(); };
        } else {
            // A pending write makes the single backend's pre-read barrier
            // fail. It must not reach the modifier or enqueue a deletion.
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                      queued->Upsert(nullptr, {42}, {{{"L1", target}}}, PropertyMapVector(1)));
        }
        int modifier_calls = 0;
        const auto removed = meta_indexer_->ReadModifyWriteLocationsForMaintenance(
            request_context_.get(),
            {42},
            {{"L1"}},
            [&modifier_calls](const std::vector<ErrorCode> &ecs,
                              const LocationIdVector &,
                              size_t,
                              CacheLocationVector &,
                              PropertyMap &) -> LocationModifierResult {
                ++modifier_calls;
                return {MA_DELETE, ecs};
            },
            true);
        EXPECT_EQ(drain_writes ? EC_OK : EC_ERROR, removed.ec);
        EXPECT_EQ(std::vector<ErrorCode>{drain_writes ? EC_OK : EC_TIMEOUT}, removed.per_location_error_codes[0]);
        EXPECT_EQ(drain_writes ? 1 : 0, modifier_calls);
        EXPECT_EQ(drain_writes ? 2 : 1, queued->sync_calls);
        EXPECT_EQ(drain_writes ? 0u : 1u, queued->pending.size());
        EXPECT_EQ(drain_writes ? 0u : 1u, meta_indexer_->GetKeyCount());
        queued->Drain();
    }
}

TEST_F(MetaIndexerTest, TestSingleTargetRmwPreservesCapacityAndExistingKeySemantics) {
    const std::string config_str = R"({
        "max_key_count" : 2,
        "mutex_shard_num" : 2,
        "batch_key_size" : 100,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(config_str));
    ASSERT_TRUE(meta_indexer_->SupportsSingleLocationRmw());

    const std::string target_id = "target";
    const std::string sibling_id = "sibling";
    auto old_target = std::make_shared<CacheLocation>();
    old_target->set_id(target_id);
    auto sibling = std::make_shared<CacheLocation>();
    sibling->set_id(sibling_id);
    CacheLocationMapVector seed_locations(2);
    seed_locations[0].emplace(target_id, old_target);
    seed_locations[1].emplace(sibling_id, sibling);
    PropertyMapVector seed_properties(2);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {1, 2}, seed_locations, seed_properties).ec);
    ASSERT_EQ(2u, meta_indexer_->GetKeyCount());

    const KeyVector keys{1, 2, 3};
    const LocationIdRefVector target_ids{&target_id, &target_id, &target_id};
    std::vector<CacheLocationConstPtr> replacements(keys.size());
    const long old_target_use_count = old_target.use_count();
    const auto modifier = [&replacements, &old_target, old_target_use_count](ErrorCode get_ec,
                                                                             const LocationId &location_id,
                                                                             size_t key_index,
                                                                             const CacheLocation *existing_location,
                                                                             CacheLocationConstPtr &out_location) {
        if (key_index == 0) {
            EXPECT_EQ(EC_OK, get_ec);
            EXPECT_EQ(old_target.get(), existing_location);
            // The fused local read borrows the immutable value from the pinned
            // cache item; it must not increment the shared_ptr control block.
            EXPECT_EQ(old_target_use_count, old_target.use_count());
        } else {
            EXPECT_EQ(EC_NOENT, get_ec);
            EXPECT_EQ(nullptr, existing_location);
        }
        auto replacement = std::make_shared<CacheLocation>();
        replacement->set_id(location_id);
        replacement->set_status(CLS_SERVING);
        replacements[key_index] = replacement;
        out_location = std::move(replacement);
        return ModifierResult{MA_OK, EC_OK};
    };

    const auto result =
        meta_indexer_->ReadModifyWriteSingleTargetLocations(request_context_.get(), keys, target_ids, modifier);
    EXPECT_EQ(EC_PARTIAL_OK, result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOSPC}), result.error_codes);
    EXPECT_EQ(2u, meta_indexer_->GetKeyCount());
    EXPECT_EQ(3u, meta_indexer_->GetLocationCount());

    CacheLocationMapVector stored_locations;
    const auto get_result = meta_indexer_->GetLocations(request_context_.get(), keys, stored_locations);
    EXPECT_EQ(EC_PARTIAL_OK, get_result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}), get_result.error_codes);
    ASSERT_EQ(1u, stored_locations[0].size());
    EXPECT_EQ(replacements[0], stored_locations[0].at(target_id));
    ASSERT_EQ(2u, stored_locations[1].size());
    EXPECT_EQ(sibling, stored_locations[1].at(sibling_id));
    EXPECT_EQ(replacements[1], stored_locations[1].at(target_id));
    EXPECT_TRUE(stored_locations[2].empty());

    size_t skip_calls = 0;
    const auto skip_result =
        meta_indexer_->ReadModifyWriteSingleTargetLocations(request_context_.get(),
                                                            {3},
                                                            LocationIdRefVector{&target_id},
                                                            [&skip_calls](ErrorCode get_ec,
                                                                          const LocationId &,
                                                                          size_t,
                                                                          const CacheLocation *existing_location,
                                                                          CacheLocationConstPtr &) {
                                                                ++skip_calls;
                                                                EXPECT_EQ(EC_NOENT, get_ec);
                                                                EXPECT_EQ(nullptr, existing_location);
                                                                return ModifierResult{MA_SKIP, EC_OK};
                                                            });
    EXPECT_EQ(EC_OK, skip_result.ec);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), skip_result.error_codes);
    EXPECT_EQ(1u, skip_calls);
    EXPECT_EQ(2u, meta_indexer_->GetKeyCount());

    size_t duplicate_modifier_calls = 0;
    const auto duplicate_result = meta_indexer_->ReadModifyWriteSingleTargetLocations(
        request_context_.get(),
        {4, 4},
        LocationIdRefVector{&target_id, &target_id},
        [&duplicate_modifier_calls](
            ErrorCode, const LocationId &, size_t, const CacheLocation *, CacheLocationConstPtr &) {
            ++duplicate_modifier_calls;
            return ModifierResult{MA_SKIP, EC_OK};
        });
    EXPECT_EQ(EC_BADARGS, duplicate_result.ec);
    EXPECT_TRUE(duplicate_result.error_codes.empty());
    EXPECT_EQ(0u, duplicate_modifier_calls);
}

// Verifies the invariants of MakeBatches() that callers rely on, regardless
// of the exact shard distribution (which is now hash-driven and therefore
// not deterministic across keys):
//   * every input key appears in exactly one batch;
//   * global_indices preserves the original positions in `keys`;
//   * within a batch, all keys belong to the shards listed in shard_indices;
//   * each shard_indices entry is a distinct shard;
//   * no key/location/property payload is copied into the descriptor.
TEST_F(MetaIndexerTest, TestMakeBatches) {
    std::string configStr = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,
        "batch_key_size" : 2,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(configStr));
    ASSERT_EQ(100, meta_indexer_->max_key_count_);
    ASSERT_EQ(7, meta_indexer_->mutex_shard_mask_);
    ASSERT_EQ(2, meta_indexer_->batch_key_size_);
    ASSERT_EQ(META_LOCAL_BACKEND_TYPE_STR, GetPersistentStorageType(*meta_indexer_));

    KeyVector keys = {0, 1, 2, 3, 4, 8, 9, 80, 800};
    auto batches = meta_indexer_->MakeBatches(keys);

    std::vector<int32_t> covered_indexs;
    for (const auto &batch : batches) {
        std::set<int32_t> shards_in_batch(batch.shard_indices.begin(), batch.shard_indices.end());
        ASSERT_EQ(shards_in_batch.size(), batch.shard_indices.size()) << "duplicate shard in one batch";
        ASSERT_TRUE(std::is_sorted(batch.shard_indices.begin(), batch.shard_indices.end()));
        for (const int32_t origin_idx : batch.global_indices) {
            const int32_t shard = meta_indexer_->GetMutexShardIndex(keys[origin_idx]);
            ASSERT_TRUE(shards_in_batch.count(shard) > 0)
                << "key " << keys[origin_idx] << " hashed to shard " << shard
                << " but the batch only locked shards declared in shard_indices";
            covered_indexs.push_back(origin_idx);
        }
    }
    std::sort(covered_indexs.begin(), covered_indexs.end());
    std::vector<int32_t> expected_indexs(keys.size());
    std::iota(expected_indexs.begin(), expected_indexs.end(), 0);
    ASSERT_EQ(expected_indexs, covered_indexs);
}

TEST_F(MetaIndexerTest, TestPureLocalMutexShardsReuseLruHashSeed) {
    std::string configStr = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 16,
        "batch_key_size" : 4,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(configStr));

    auto *local_backend = dynamic_cast<MetaLocalBackend *>(meta_indexer_->backend_manager_->persistent_backend_.get());
    ASSERT_NE(nullptr, local_backend);
    uint32_t lru_hash_seed = 0;
    ASSERT_TRUE(local_backend->GetCacheHashSeed(lru_hash_seed));
    ASSERT_EQ(static_cast<uint64_t>(lru_hash_seed), meta_indexer_->mutex_shard_hash_seed_);

    const KeyVector keys = {KeyType{0},
                            KeyType{1},
                            KeyType{2},
                            KeyType{17},
                            KeyType{1'000},
                            KeyType{94'422},
                            std::numeric_limits<KeyType>::max()};
    for (KeyType key : keys) {
        const uint64_t lru_hash = Hash64(reinterpret_cast<const char *>(&key), sizeof(key), lru_hash_seed);
        EXPECT_EQ(static_cast<int32_t>(lru_hash & meta_indexer_->mutex_shard_mask_),
                  meta_indexer_->GetMutexShardIndex(key));
    }
}

TEST_F(MetaIndexerTest, TestMakeBatchesPreservesOrderWithinEachShard) {
    std::string configStr = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 16,
        "batch_key_size" : 3,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(configStr));
    ASSERT_EQ(100, meta_indexer_->max_key_count_);
    ASSERT_EQ(15, meta_indexer_->mutex_shard_mask_);
    ASSERT_EQ(3, meta_indexer_->batch_key_size_);
    ASSERT_EQ(META_LOCAL_BACKEND_TYPE_STR, GetPersistentStorageType(*meta_indexer_));

    KeyVector keys = {0, 4, 7, 16, 20, 32, 33, 34, 35, 64};
    auto batches = meta_indexer_->MakeBatches(keys);

    std::vector<int32_t> covered_indexs;
    for (const auto &batch : batches) {
        int32_t previous_shard = -1;
        int32_t previous_index = -1;
        for (const int32_t origin_idx : batch.global_indices) {
            const int32_t shard = meta_indexer_->GetMutexShardIndex(keys[origin_idx]);
            EXPECT_GE(shard, previous_shard);
            if (shard == previous_shard) {
                EXPECT_GT(origin_idx, previous_index);
            }
            previous_shard = shard;
            previous_index = origin_idx;
            covered_indexs.push_back(origin_idx);
        }
    }
    std::sort(covered_indexs.begin(), covered_indexs.end());
    std::vector<int32_t> expected_indexs(keys.size());
    std::iota(expected_indexs.begin(), expected_indexs.end(), 0);
    ASSERT_EQ(expected_indexs, covered_indexs);
}

TEST_F(MetaIndexerTest, TestLocalSimple) {
    std::string configStr = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,        
        "batch_key_size" : 2,
        "meta_storage_backend_config" : {
            "storage_type" : "local"
        }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(configStr));
    ASSERT_EQ(100, meta_indexer_->max_key_count_);
    ASSERT_EQ(7, meta_indexer_->mutex_shard_mask_);
    ASSERT_EQ(META_LOCAL_BACKEND_TYPE_STR, GetPersistentStorageType(*meta_indexer_));
    DoSimpleTest();
}

TEST_F(MetaIndexerTest, TestMultiThread) {
    std::string configStr = R"({
        "max_key_count" : 10000,
        "mutex_shard_num" : 16,        
        "batch_key_size" : 4,
        "meta_storage_backend_config" : {
            "storage_type" : "local"
        }
    })";
    ASSERT_EQ(EC_OK, InitIndexer(configStr));
    ASSERT_EQ(10000, meta_indexer_->max_key_count_);
    ASSERT_EQ(15, meta_indexer_->mutex_shard_mask_);
    ASSERT_EQ(4, meta_indexer_->batch_key_size_);
    ASSERT_EQ(META_LOCAL_BACKEND_TYPE_STR, GetPersistentStorageType(*meta_indexer_));
    DoMultiThreadTest();
}

TEST_F(MetaIndexerTest, TestLogicalLocationCountTracksSuccessfulChanges) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({"max_key_count":100,"mutex_shard_num":8,"batch_key_size":2,
                                  "meta_storage_backend_config":{"storage_type":"local"}})"));
    CacheLocationMapVector seed{{{"a", MakeLocation("a", "uri_a")}, {"b", MakeLocation("b", "uri_b")}}};
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {1}, seed, properties).ec);
    EXPECT_EQ(2u, meta_indexer_->GetLocationCount());
    seed = {{{"a", MakeLocation("a", "new_uri")}}};
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {1}, seed, properties).ec);
    EXPECT_EQ(1u, meta_indexer_->GetLocationCount());

    const auto upsert = [](const std::vector<ErrorCode> &,
                           const LocationIdVector &ids,
                           size_t,
                           CacheLocationVector &locations,
                           PropertyMap &) {
        std::vector<ErrorCode> errors(ids.size(), EC_OK);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == "rejected") {
                errors[i] = EC_BADARGS;
            } else {
                locations[i] = MakeLocation(ids[i], "uri");
            }
        }
        return LocationModifierResult{MA_OK, std::move(errors)};
    };
    for (int attempt = 0; attempt < 2; ++attempt) {
        ASSERT_EQ(
            EC_OK,
            meta_indexer_->ReadModifyWriteTargetLocations(request_context_.get(), {1}, {{"a", "c", "rejected"}}, upsert)
                .ec);
        EXPECT_EQ(2u, meta_indexer_->GetLocationCount());
    }
    meta_indexer_->max_key_count_ = meta_indexer_->GetKeyCount();
    const LocationResult rejected =
        meta_indexer_->ReadModifyWriteTargetLocations(request_context_.get(), {2}, {{"new"}}, upsert);
    EXPECT_NE(EC_OK, rejected.ec);
    EXPECT_EQ(2u, meta_indexer_->GetLocationCount());

    const auto erase =
        [](const std::vector<ErrorCode> &, const LocationIdVector &ids, size_t, CacheLocationVector &, PropertyMap &) {
            return LocationModifierResult{MA_DELETE, std::vector<ErrorCode>(ids.size(), EC_OK)};
        };
    for (int attempt = 0; attempt < 2; ++attempt) {
        ASSERT_EQ(
            EC_OK,
            meta_indexer_
                ->ReadModifyWriteLocationsForMaintenance(request_context_.get(), {1}, {{"c", "missing"}}, erase, true)
                .ec);
        EXPECT_EQ(1u, meta_indexer_->GetLocationCount());
    }
    const auto add = [](const LocationIdVector &, ErrorCode, size_t, PropertyMap &, CacheLocationMap &locations) {
        EXPECT_TRUE(locations.emplace("a", MakeLocation("a", "changed")).second);
        EXPECT_TRUE(locations.emplace("extra", MakeLocation("extra", "uri")).second);
        return std::make_pair(MA_OK, EC_OK);
    };
    ASSERT_EQ(EC_OK, meta_indexer_->ReadModifyWriteBlock(request_context_.get(), {1}, add).ec);
    EXPECT_EQ(2u, meta_indexer_->GetLocationCount());
    const auto remove = [](const LocationIdVector &, ErrorCode, size_t, PropertyMap &, CacheLocationMap &) {
        return std::make_pair(MA_DELETE, EC_OK);
    };
    ASSERT_EQ(EC_OK, meta_indexer_->ReadModifyWriteBlock(request_context_.get(), {1}, remove).ec);
    EXPECT_EQ(0u, meta_indexer_->GetLocationCount());
    seed = {{{"a", MakeLocation("a", "uri")}, {"b", MakeLocation("b", "uri")}}};
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {1}, seed, properties).ec);
    ASSERT_EQ(EC_OK, meta_indexer_->Delete(request_context_.get(), {1}).ec);
    EXPECT_EQ(0u, meta_indexer_->GetLocationCount());
}

TEST_F(MetaIndexerTest, TestLegacyMetadataStartsLogicalLocationCountAtZero) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({"max_key_count":100,"mutex_shard_num":8,
                                  "meta_storage_backend_config":{"storage_type":"dummy"}})"));
    PropertyMap metadata{{METADATA_PROPERTY_KEY_COUNT, "3"}};
    ASSERT_EQ(EC_OK, meta_indexer_->backend_manager_->PutMetaData(metadata));
    ASSERT_EQ(EC_OK, meta_indexer_->RecoverMetaData());
    EXPECT_EQ(3, meta_indexer_->GetKeyCount());
    EXPECT_EQ(0u, meta_indexer_->GetLocationCount());
    ASSERT_EQ(EC_OK, meta_indexer_->SaveMetaData());
    PropertyMap saved_metadata;
    ASSERT_EQ(EC_OK, meta_indexer_->backend_manager_->GetMetaData(saved_metadata));
    EXPECT_EQ("3", saved_metadata[METADATA_PROPERTY_KEY_COUNT]);
    EXPECT_EQ("0", saved_metadata[METADATA_PROPERTY_LOCATION_COUNT]);

    metadata[METADATA_PROPERTY_LOCATION_COUNT] = "7";
    ASSERT_EQ(EC_OK, meta_indexer_->backend_manager_->PutMetaData(metadata));
    ASSERT_EQ(EC_OK, meta_indexer_->RecoverMetaData());
    EXPECT_EQ(7u, meta_indexer_->GetLocationCount());

    metadata[METADATA_PROPERTY_KEY_COUNT] = "-1";
    ASSERT_EQ(EC_OK, meta_indexer_->backend_manager_->PutMetaData(metadata));
    EXPECT_EQ(EC_ERROR, meta_indexer_->RecoverMetaData());
    EXPECT_EQ(3u, meta_indexer_->GetKeyCount());
}

TEST_F(MetaIndexerTest, TestMetadataPersistAndRecover) {
    const std::string configStr = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,
        "persist_metadata_interval_time_ms" : 0,
        "meta_storage_backend_config" : { "storage_type" : "dummy" }
    })";
    const auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
    meta_indexer_config->FromJsonString(configStr);
    const std::string path = GetPrivateTestRuntimeDataPath() + "meta_dummy_backend_file";
    meta_indexer_config->meta_storage_backend_config_->SetStorageUri("file://" + path);

    // verify fresh init behavior
    {
        meta_indexer_ = std::make_shared<MetaIndexer>();
        ASSERT_EQ(ErrorCode::EC_OK, meta_indexer_->Init(/* instance_id */ "test_instance_01", meta_indexer_config));

        ASSERT_EQ(0, meta_indexer_->GetKeyCount());
        for (auto &v : meta_indexer_->storage_usage_data_.storage_usage_by_type_) {
            ASSERT_EQ(0, v.load());
        }
    }

    // persist
    meta_indexer_->key_count_.store(3);
    meta_indexer_->location_count_.store(5);
    const std::vector<std::uint64_t> expected_usage_vec{1, 100, 200, 300, 400, 500, 600, 700, 800, 900};
    ASSERT_EQ(expected_usage_vec.size(), meta_indexer_->storage_usage_data_.storage_usage_by_type_.size());
    for (std::size_t i = 0; i != meta_indexer_->storage_usage_data_.storage_usage_by_type_.size(); ++i) {
        meta_indexer_->storage_usage_data_.storage_usage_by_type_.at(i).store(expected_usage_vec.at(i));
    }
    meta_indexer_->PersistMetaData();
    meta_indexer_->persist_metadata_interval_time_ms_ = 1000;
    meta_indexer_->key_count_.store(4);
    meta_indexer_->location_count_.store(6);

    // verify recovery behavior
    {
        meta_indexer_ = std::make_shared<MetaIndexer>();
        ASSERT_EQ(ErrorCode::EC_OK, meta_indexer_->Init(/* instance_id */ "test_instance_01", meta_indexer_config));

        ASSERT_EQ(4, meta_indexer_->GetKeyCount());
        ASSERT_EQ(6u, meta_indexer_->GetLocationCount());
        for (std::size_t i = 0; i != meta_indexer_->storage_usage_data_.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), meta_indexer_->storage_usage_data_.storage_usage_by_type_.at(i).load());
        }
    }
}

TEST_F(MetaIndexerTest, TestRetireDeletesMetadataWithoutDestructorRewrite) {
    auto config = std::make_shared<MetaIndexerConfig>();
    config->SetMutexShardNum(8);
    config->SetMaxKeyCount(100);
    config->SetPersistMetaDataIntervalTimeMs(1000);
    auto backend_config = std::make_shared<MetaStorageBackendConfig>("dummy");
    const std::string path = GetPrivateTestRuntimeDataPath() + "finalize_removal";
    backend_config->SetStorageUri("file://" + path);
    config->SetMetaStorageBackendConfig(backend_config);

    auto indexer = std::make_shared<MetaIndexer>();
    ASSERT_EQ(EC_OK, indexer->Init("finalize_removal", config));
    indexer->key_count_.store(3);
    indexer->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS, 1024);
    indexer->PersistMetaData();
    indexer->key_count_.store(0);
    indexer->storage_usage_data_.Reset();
    ASSERT_EQ(EC_OK, indexer->Retire());
    indexer.reset();
    EXPECT_FALSE(std::filesystem::exists(path + "_finalize_removal"));

    auto recovered = std::make_shared<MetaIndexer>();
    ASSERT_EQ(EC_OK, recovered->Init("finalize_removal", config));
    EXPECT_EQ(0, recovered->GetKeyCount());
    EXPECT_EQ(0, recovered->GetStorageUsage());
    FieldMap metadata;
    EXPECT_EQ(EC_NOENT, recovered->backend_manager_->GetMetaData(metadata));
}

TEST_F(MetaIndexerTest, TestStorageUsageDataManipulation) {
    std::string configStr = R"({
        "max_key_count" : 100,
        "mutex_shard_num" : 8,
        "persist_metadata_interval_time_ms" : 0,
        "meta_storage_backend_config" : { "storage_type" : "local" }
    })";

    ASSERT_EQ(EC_OK, InitIndexer(configStr));

    // test get/set
    {
        meta_indexer_->storage_usage_data_.Reset();
        ASSERT_EQ(0, meta_indexer_->GetStorageUsage());

        auto type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
        std::vector<std::uint64_t> expected_usage_vec{0, 100, 200, 300, 400, 0, 0, 700, 800, 900};

        type = DataStorageType::DATA_STORAGE_TYPE_HF3FS;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));

        type = DataStorageType::DATA_STORAGE_TYPE_MOONCAKE;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));

        type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));

        type = DataStorageType::DATA_STORAGE_TYPE_NFS;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));

        type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));

        type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));

        type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));

        for (std::size_t i = 0; i != meta_indexer_->storage_usage_data_.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), meta_indexer_->storage_usage_data_.storage_usage_by_type_.at(i).load());
        }

        type = DataStorageType::DATA_STORAGE_TYPE_HF3FS;
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));

        type = DataStorageType::DATA_STORAGE_TYPE_MOONCAKE;
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));

        type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));

        type = DataStorageType::DATA_STORAGE_TYPE_NFS;
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));

        type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5;
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));

        type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));

        type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));
        ASSERT_EQ(300, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));

        std::uint64_t expect_usage = 0;
        for (std::size_t i = 0; i < expected_usage_vec.size(); ++i) {
            const auto usage_type = static_cast<DataStorageType>(i);
            if (!IsEventReportStorageType(usage_type)) {
                expect_usage += expected_usage_vec[i];
            }
        }
        ASSERT_EQ(expect_usage, meta_indexer_->GetStorageUsage());
    }

    // test add/sub
    {
        meta_indexer_->storage_usage_data_.Reset();
        auto type = DataStorageType::DATA_STORAGE_TYPE_UNKNOWN;
        std::vector<std::uint64_t> expected_usage_vec{0, 100, 200, 300, 400, 0, 0, 0, 0, 900};

        type = DataStorageType::DATA_STORAGE_TYPE_HF3FS;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));
        meta_indexer_->AddStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)) + 16,
                  meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 1024);         // would underflow
        ASSERT_EQ(0, meta_indexer_->GetStorageUsageByType(type)); // expect to be proper handled

        type = DataStorageType::DATA_STORAGE_TYPE_MOONCAKE;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));
        meta_indexer_->AddStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)) + 16,
                  meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 1024);         // would underflow
        ASSERT_EQ(0, meta_indexer_->GetStorageUsageByType(type)); // expect to be proper handled

        type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));
        meta_indexer_->AddStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)) + 16,
                  meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 1024);         // would underflow
        ASSERT_EQ(0, meta_indexer_->GetStorageUsageByType(type)); // expect to be proper handled

        type = DataStorageType::DATA_STORAGE_TYPE_NFS;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));
        meta_indexer_->AddStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)) + 16,
                  meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 1024);         // would underflow
        ASSERT_EQ(0, meta_indexer_->GetStorageUsageByType(type)); // expect to be proper handled

        type = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD;
        meta_indexer_->SetStorageUsageByType(type, expected_usage_vec.at(static_cast<std::size_t>(type)));
        meta_indexer_->AddStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)) + 16,
                  meta_indexer_->GetStorageUsageByType(type));
        meta_indexer_->SubStorageUsageByType(type, 16);
        ASSERT_EQ(expected_usage_vec.at(static_cast<std::size_t>(type)), meta_indexer_->GetStorageUsageByType(type));
    }

    // test special case: DATA_STORAGE_TYPE_VCNS_HF3FS behavior as DATA_STORAGE_TYPE_HF3FS
    {
        meta_indexer_->storage_usage_data_.Reset();
        std::vector<std::uint64_t> expected_usage_vec{0, 128, 0, 0, 0, 0, 0, 0, 0, 0};

        meta_indexer_->SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS, 128);
        ASSERT_EQ(128, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
        ASSERT_EQ(128, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        for (std::size_t i = 0; i != meta_indexer_->storage_usage_data_.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), meta_indexer_->storage_usage_data_.storage_usage_by_type_.at(i).load());
        }

        meta_indexer_->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS, 16);
        ASSERT_EQ(128 + 16, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
        ASSERT_EQ(128 + 16, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));

        meta_indexer_->SubStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS, 16);
        ASSERT_EQ(128, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
        ASSERT_EQ(128, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        for (std::size_t i = 0; i != meta_indexer_->storage_usage_data_.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), meta_indexer_->storage_usage_data_.storage_usage_by_type_.at(i).load());
        }

        meta_indexer_->SubStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS, 1024); // would underflow
        ASSERT_EQ(0, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS));
        ASSERT_EQ(0, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        expected_usage_vec[1] = 0;
        for (std::size_t i = 0; i != meta_indexer_->storage_usage_data_.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), meta_indexer_->storage_usage_data_.storage_usage_by_type_.at(i).load());
        }
    }
}

TEST_F(MetaIndexerTest, TestStorageUsageDataSeriDeseri) {
    StorageUsageData storage_usage_data;

    // Successful round-trip: serialize then deserialize
    {
        std::vector<std::uint64_t> expected_usage_vec{1, 100, 200, 300, 400, 500, 600, 700, 800, 900};

        storage_usage_data.Reset();
        for (std::size_t i = 0; i != expected_usage_vec.size(); ++i) {
            storage_usage_data.storage_usage_by_type_.at(i).store(expected_usage_vec.at(i));
        }

        std::string serialized = storage_usage_data.Serialize();
        ASSERT_EQ(
            R"({"unknown":1,"hf3fs":100,"mooncake":200,"pace":300,"file":400,"vcns_hf3fs":500,"dummy":600,"event_report_l1p5":700,"event_report_l2":800,"pace_ssd":900})",
            serialized);

        storage_usage_data.Reset();
        ASSERT_EQ(EC_OK, storage_usage_data.Deserialize(serialized));
        for (std::size_t i = 0; i != storage_usage_data.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), storage_usage_data.storage_usage_by_type_.at(i).load());
        }
    }

    // Legal input: keys in different order
    {
        const std::vector<std::uint64_t> expected_usage_vec{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        storage_usage_data.Reset();
        ASSERT_EQ(
            EC_OK,
            storage_usage_data.Deserialize(
                R"({"pace_ssd":10,"event_report_l2":9,"event_report_l1p5":8,"dummy":7,"vcns_hf3fs":6,"file":5,"pace":4,"mooncake":3,"hf3fs":2,"unknown":1})"));
        for (std::size_t i = 0; i != storage_usage_data.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), storage_usage_data.storage_usage_by_type_.at(i).load());
        }
    }

    // Legal input: partial JSON (missing keys default to 0)
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 99);
        ASSERT_EQ(EC_OK, storage_usage_data.Deserialize(R"({"hf3fs":100,"mooncake":200})"));
        ASSERT_EQ(100, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
        ASSERT_EQ(200, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
        ASSERT_EQ(0, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
        ASSERT_EQ(0, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD));
        ASSERT_EQ(0, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
        ASSERT_EQ(0, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_DUMMY));
    }

    // Keep persisted metadata readable by older binaries until SSD accounting
    // is actually used; a zero-valued new field is intentionally omitted.
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 10);
        EXPECT_EQ(
            R"({"unknown":0,"hf3fs":0,"mooncake":0,"pace":10,"file":0,"vcns_hf3fs":0,"dummy":0,"event_report_l1p5":0,"event_report_l2":0})",
            storage_usage_data.Serialize());
    }

    // Legal input: whitespace-padded JSON
    {
        const std::vector<std::uint64_t> expected_usage_vec{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        storage_usage_data.Reset();
        ASSERT_EQ(EC_OK,
                  storage_usage_data.Deserialize("  "
                                                 "{\"unknown\":1,\"hf3fs\":2,\"mooncake\":3,\"pace\":4,\"file\":5,"
                                                 "\"vcns_hf3fs\":6,\"dummy\":7,\"event_report_l1p5\":8,"
                                                 "\"event_report_l2\":9,\"pace_ssd\":10}  "));
        for (std::size_t i = 0; i != storage_usage_data.storage_usage_by_type_.size(); ++i) {
            ASSERT_EQ(expected_usage_vec.at(i), storage_usage_data.storage_usage_by_type_.at(i).load());
        }
    }

    // Empty string
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 888);
        ASSERT_EQ(EC_ERROR, storage_usage_data.Deserialize(""));
        // Original data must not be modified on error
        ASSERT_EQ(888, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    }

    // Malformed data: not valid JSON (old comma-separated format)
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 777);
        ASSERT_EQ(EC_ERROR, storage_usage_data.Deserialize("0,abc,2,3,4,5"));
        // Original data must not be modified on error
        ASSERT_EQ(777, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    }

    // Malformed data: JSON array instead of object
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 777);
        ASSERT_EQ(EC_ERROR, storage_usage_data.Deserialize("[1,2,3,4,5,6]"));
        // Original data must not be modified on error
        ASSERT_EQ(777, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    }

    // Malformed data: non-integer value for a key
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 777);
        ASSERT_EQ(EC_ERROR,
                  storage_usage_data.Deserialize(
                      R"({"unknown":0,"hf3fs":"not_a_number","mooncake":2,"pace":3,"file":4,"vcns_hf3fs":5})"));
        // Original data must not be modified on error
        ASSERT_EQ(777, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    }

    // Malformed data: floating-point value
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 777);
        ASSERT_EQ(EC_ERROR,
                  storage_usage_data.Deserialize(
                      R"({"unknown":0,"hf3fs":1.5,"mooncake":2,"pace":3,"file":4,"vcns_hf3fs":5})"));
        // Original data must not be modified on error
        ASSERT_EQ(777, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    }

    // Unrecognized key: must be rejected and leave data unchanged
    {
        storage_usage_data.Reset();
        storage_usage_data.SetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 888);
        ASSERT_EQ(EC_ERROR, storage_usage_data.Deserialize(R"({"future_type": 999, "hf3fs": 10})"));
        // Original data must not be modified on error
        ASSERT_EQ(888, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    }

    // "unknown" is a legitimate key and must still be accepted.
    {
        storage_usage_data.Reset();
        ASSERT_EQ(EC_OK, storage_usage_data.Deserialize(R"({"unknown":7,"hf3fs":10})"));
        ASSERT_EQ(7u,
                  storage_usage_data.storage_usage_by_type_
                      .at(static_cast<std::size_t>(DataStorageType::DATA_STORAGE_TYPE_UNKNOWN))
                      .load());
        ASSERT_EQ(10, storage_usage_data.GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    }
}

TEST_F(MetaIndexerTest, RecoverySnapshotBatchRespectsInstanceLimitAndBounds) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "batch_key_size": 16,
        "meta_storage_backend_config": {"storage_type": "local"}
    })"));
    EXPECT_EQ(16u, meta_indexer_->GetRecoveryBatchKeySize());
    meta_indexer_->batch_key_size_ = 1024;
    EXPECT_EQ(128u, meta_indexer_->GetRecoveryBatchKeySize());
    meta_indexer_->batch_key_size_ = 0;
    EXPECT_EQ(1u, meta_indexer_->GetRecoveryBatchKeySize());
}

TEST_F(MetaIndexerTest, TestEffectiveBatchKeySizeLocalAndRecover) {
    ScopedEnv default_cap("KVCM_META_LOCAL_BATCH_KEY_SIZE", nullptr);
    const std::string local_1024 = R"({
        "max_key_count": 2048,
        "mutex_shard_num": 256,
        "batch_key_size": 1024,
        "meta_storage_backend_config": {"storage_type": "local"}
    })";
    ASSERT_EQ(EC_OK, InitIndexer(local_1024));
    EXPECT_EQ(64u, meta_indexer_->GetEffectiveBatchKeySize(true));
    EXPECT_EQ(64u, meta_indexer_->GetEffectiveBatchKeySize(false));
    KeyVector keys(200);
    std::iota(keys.begin(), keys.end(), 1);
    EXPECT_GT(meta_indexer_->MakeBatches(keys).size(), 1u);

    auto &manager = *meta_indexer_->backend_manager_;
    auto saved_persistent = std::move(manager.persistent_backend_);
    manager.cache_backend_ = std::make_unique<MetaLocalBackend>();
    manager.persistent_backend_ = std::make_unique<MetaAsyncRedisBackend>();
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover, std::memory_order_release);
    EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(true));
    EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(false));
    EXPECT_EQ(1u, meta_indexer_->MakeBatches(keys).size());
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning, std::memory_order_release);
    EXPECT_EQ(64u, meta_indexer_->GetEffectiveBatchKeySize(true));
    EXPECT_EQ(64u, meta_indexer_->GetEffectiveBatchKeySize(false));
    EXPECT_GT(meta_indexer_->MakeBatches(keys).size(), 1u);

    // Cached + sync Redis keeps full batch_key_size on writes while tightening local reads.
    manager.persistent_backend_ = std::make_unique<MetaRedisBackend>();
    EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(true));
    EXPECT_EQ(64u, meta_indexer_->GetEffectiveBatchKeySize(false));
    EXPECT_EQ(1u, meta_indexer_->MakeBatches(keys).size());
    manager.cache_backend_.reset();
    EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(true));
    EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(false));
    manager.persistent_backend_ = std::move(saved_persistent);

    const std::string dummy_1024 = R"({
        "max_key_count": 2048,
        "mutex_shard_num": 256,
        "batch_key_size": 1024,
        "meta_storage_backend_config": {"storage_type": "dummy"}
    })";
    ASSERT_EQ(EC_OK, InitIndexer(dummy_1024));
    EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(true));
    EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(false));

    {
        ScopedEnv disable_cap("KVCM_META_LOCAL_BATCH_KEY_SIZE", "0");
        ASSERT_EQ(EC_OK, InitIndexer(local_1024));
        EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(true));
    }
    {
        ScopedEnv neg_cap("KVCM_META_LOCAL_BATCH_KEY_SIZE", "-5");
        ASSERT_EQ(EC_OK, InitIndexer(local_1024));
        EXPECT_EQ(1024u, meta_indexer_->GetEffectiveBatchKeySize(true));
    }
    {
        ScopedEnv bad_cap("KVCM_META_LOCAL_BATCH_KEY_SIZE", "bad");
        ASSERT_EQ(EC_OK, InitIndexer(local_1024));
        EXPECT_EQ(64u, meta_indexer_->GetEffectiveBatchKeySize(true));
    }
    {
        ScopedEnv custom_cap("KVCM_META_LOCAL_BATCH_KEY_SIZE", "16");
        ASSERT_EQ(EC_OK, InitIndexer(local_1024));
        EXPECT_EQ(16u, meta_indexer_->GetEffectiveBatchKeySize(true));
        ASSERT_EQ(EC_OK, InitIndexer(R"({
            "max_key_count": 2048,
            "mutex_shard_num": 256,
            "batch_key_size": 8,
            "meta_storage_backend_config": {"storage_type": "local"}
        })"));
        EXPECT_EQ(8u, meta_indexer_->GetEffectiveBatchKeySize(true));
    }
}

TEST_F(MetaIndexerTest, TestMakeBatchesFlatSortMatchesShardGroupingAndOrder) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count": 2048,
        "mutex_shard_num": 16,
        "batch_key_size": 5,
        "meta_storage_backend_config": {"storage_type": "local"}
    })"));

    // Empty and single-key boundaries.
    EXPECT_TRUE(meta_indexer_->MakeBatches({}).empty());
    {
        const auto single = meta_indexer_->MakeBatches({42});
        ASSERT_EQ(1u, single.size());
        EXPECT_EQ((std::vector<int32_t>{meta_indexer_->GetMutexShardIndex(42)}), single[0].shard_indices);
        EXPECT_EQ((std::vector<int32_t>{0}), single[0].global_indices);
    }

    // Interleaved keys across multiple shards with duplicate keys.
    KeyVector keys;
    keys.reserve(40);
    for (int64_t k = 30; k >= 1; --k) {
        keys.push_back(k);
    }
    for (int64_t k = 1; k <= 10; ++k) {
        keys.push_back(k); // duplicates to verify in-shard input order preservation
    }

    const auto batches = meta_indexer_->MakeBatches(keys);
    ASSERT_GT(batches.size(), 1u);

    // Build reference batches using std::map<shard, vector<index>> semantics.
    std::map<int32_t, std::vector<int32_t>> expected_by_shard;
    for (int32_t i = 0; i < static_cast<int32_t>(keys.size()); ++i) {
        expected_by_shard[meta_indexer_->GetMutexShardIndex(keys[i])].push_back(i);
    }
    const size_t limit = meta_indexer_->GetEffectiveBatchKeySize(true);
    std::vector<std::vector<int32_t>> expected_shards;
    std::vector<std::vector<int32_t>> expected_indices;
    std::vector<int32_t> cur_shards;
    std::vector<int32_t> cur_indices;
    size_t shards_emitted = 0;
    for (const auto &[shard, indices] : expected_by_shard) {
        cur_shards.push_back(shard);
        cur_indices.insert(cur_indices.end(), indices.begin(), indices.end());
        ++shards_emitted;
        if (cur_indices.size() >= limit || shards_emitted == expected_by_shard.size()) {
            expected_shards.push_back(std::move(cur_shards));
            expected_indices.push_back(std::move(cur_indices));
            cur_shards.clear();
            cur_indices.clear();
        }
    }

    ASSERT_EQ(expected_shards.size(), batches.size());
    for (size_t i = 0; i < batches.size(); ++i) {
        EXPECT_EQ(expected_shards[i], batches[i].shard_indices);
        EXPECT_EQ(expected_indices[i], batches[i].global_indices);
    }
}

TEST_F(MetaIndexerTest, TestEphemeralRmwMetricsReuseHandlesMultiBatchAndReentrancy) {
    ASSERT_EQ(EC_OK, InitIndexer(R"({
        "max_key_count": 2048,
        "mutex_shard_num": 16,
        "batch_key_size": 2,
        "meta_storage_backend_config": {"storage_type": "local"}
    })"));

    // Pick keys that land on distinct shards so nested RMW in the modifier never deadlocks.
    KeyVector outer_keys;
    std::unordered_set<int32_t> outer_shards;
    int64_t inner_key = -1;
    for (int64_t k = 1; k <= 512; ++k) {
        const int32_t shard = meta_indexer_->GetMutexShardIndex(k);
        if (outer_keys.size() < 6) {
            if (outer_shards.insert(shard).second) {
                outer_keys.push_back(k);
            }
        } else if (outer_shards.count(shard) == 0) {
            inner_key = k;
            break;
        }
    }
    ASSERT_EQ(6u, outer_keys.size());
    ASSERT_NE(-1, inner_key);

    auto make_loc = [](const std::string &id) {
        auto loc = std::make_shared<CacheLocation>();
        loc->set_id(id);
        loc->set_status(CLS_SERVING);
        loc->set_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        return loc;
    };

    auto make_metrics_context = [](const std::string &trace_id) {
        auto registry = std::make_shared<MetricsRegistry>();
        auto collector = std::make_shared<ServiceMetricsCollector>(registry);
        EXPECT_TRUE(collector->Init());
        return std::make_pair(collector, std::make_unique<RequestContext>(trace_id, collector));
    };

    // Multi-batch ReadModifyWriteBlock + nested re-entrant ReadModifyWriteBlock (exercises TLS fallback).
    auto [put_collector, put_ctx] = make_metrics_context("rmw_outer_put");
    bool nested_invoked = false;
    auto outer_add = [&](const LocationIdVector &,
                         ErrorCode,
                         size_t idx,
                         PropertyMap &,
                         CacheLocationMap &out_new_locations) -> ModifierResult {
        if (idx == 0 && !nested_invoked) {
            nested_invoked = true;
            auto inner_add = [&](const LocationIdVector &,
                                 ErrorCode,
                                 size_t,
                                 PropertyMap &,
                                 CacheLocationMap &inner_locs) -> ModifierResult {
                inner_locs.emplace("L_inner", make_loc("L_inner"));
                return {MA_OK, EC_OK};
            };
            const auto nested_res = meta_indexer_->ReadModifyWriteBlock(request_context_.get(), {inner_key}, inner_add);
            EXPECT_EQ(EC_OK, nested_res.ec);
        }
        out_new_locations.emplace("L0", make_loc("L0"));
        return {MA_OK, EC_OK};
    };
    ASSERT_EQ(EC_OK, meta_indexer_->ReadModifyWriteBlock(put_ctx.get(), outer_keys, outer_add).ec);
    EXPECT_TRUE(nested_invoked);
    int64_t put_batches = 0;
    int64_t put_keys = 0;
    KVCM_METRICS_COLLECTOR_GET_METRICS(put_collector.get(), meta_indexer, query_batch_num, put_batches);
    KVCM_METRICS_COLLECTOR_GET_METRICS(put_collector.get(), meta_indexer, read_modify_write_put_key_count, put_keys);
    EXPECT_GE(put_batches, 2);
    EXPECT_EQ(static_cast<int64_t>(outer_keys.size()), put_keys);

    // Repeated multi-batch ReadModifyWriteLocation calls reuse the TLS collector cleanly.
    const LocationIdsPerKey loc_ids(outer_keys.size(), {"L0"});
    for (int round = 0; round < 2; ++round) {
        auto [noop_collector, noop_ctx] = make_metrics_context("rmw_noop_" + std::to_string(round));
        auto noop_modifier = [](const std::vector<ErrorCode> &get_ecs,
                                const LocationIdVector &,
                                size_t,
                                CacheLocationVector &,
                                PropertyMap &) -> LocationModifierResult {
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, get_ecs);
            return LocationModifierResult{MA_SKIP, {EC_OK}};
        };
        const auto res = meta_indexer_->ReadModifyWriteLocation(
            noop_ctx.get(), outer_keys, loc_ids, noop_modifier, false, false);
        EXPECT_EQ(EC_OK, res.ec);
        int64_t noop_batches = 0;
        KVCM_METRICS_COLLECTOR_GET_METRICS(noop_collector.get(), meta_indexer, query_batch_num, noop_batches);
        EXPECT_GE(noop_batches, 2);
    }

    // Normal location delete followed by maintenance location delete on the same thread:
    // DeleteLocationsForMaintenance does not write cache_backend_delete_time_us, so
    // resetting transient gauges per backend call prevents stale values from leaking.
    auto delete_modifier = [](const std::vector<ErrorCode> &get_ecs,
                              const LocationIdVector &,
                              size_t,
                              CacheLocationVector &,
                              PropertyMap &) -> LocationModifierResult {
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, get_ecs);
        return LocationModifierResult{MA_DELETE, {EC_OK}};
    };
    {
        auto [normal_del_collector, normal_del_ctx] = make_metrics_context("rmw_normal_del");
        const auto res = meta_indexer_->ReadModifyWriteLocation(
            normal_del_ctx.get(), {inner_key}, {{"L_inner"}}, delete_modifier, false, false);
        ASSERT_EQ(EC_OK, res.ec);
        int64_t del_keys = 0;
        KVCM_METRICS_COLLECTOR_GET_METRICS(
            normal_del_collector.get(), meta_indexer, read_modify_write_delete_key_count, del_keys);
        EXPECT_EQ(1, del_keys);
    }
    {
        auto [maint_del_collector, maint_del_ctx] = make_metrics_context("rmw_maint_del");
        const auto res = meta_indexer_->ReadModifyWriteLocationsForMaintenance(
            maint_del_ctx.get(), outer_keys, loc_ids, delete_modifier, true);
        ASSERT_EQ(EC_OK, res.ec);
        int64_t maint_batches = 0;
        int64_t maint_del_keys = 0;
        int64_t cache_del_us = -1;
        int64_t async_timeout = -1;
        int64_t async_us = -1;
        KVCM_METRICS_COLLECTOR_GET_METRICS(maint_del_collector.get(), meta_indexer, query_batch_num, maint_batches);
        KVCM_METRICS_COLLECTOR_GET_METRICS(
            maint_del_collector.get(), meta_indexer, read_modify_write_delete_key_count, maint_del_keys);
        KVCM_METRICS_COLLECTOR_GET_METRICS(
            maint_del_collector.get(), meta_indexer, cache_backend_delete_time_us, cache_del_us);
        KVCM_METRICS_COLLECTOR_GET_METRICS(
            maint_del_collector.get(), meta_indexer, async_enqueue_timeout_key_count, async_timeout);
        KVCM_METRICS_COLLECTOR_GET_METRICS(maint_del_collector.get(), meta_indexer, async_enqueue_time_us, async_us);
        EXPECT_GE(maint_batches, 2);
        EXPECT_EQ(static_cast<int64_t>(outer_keys.size()), maint_del_keys);
        EXPECT_EQ(0, cache_del_us);
        EXPECT_EQ(0, async_timeout);
        EXPECT_EQ(0, async_us);
    }
}
