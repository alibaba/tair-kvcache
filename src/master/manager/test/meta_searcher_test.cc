#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <thread>
#include <tuple>
#include <type_traits>

#include "src/master/common/request_context.h"
#include "src/master/common/timestamp_util.h"
#include "src/master/common/unittest.h"
#include "src/master/config/instance_info.h"
#include "src/master/config/meta_indexer_config.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/manager/meta_searcher.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/meta_indexer.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/utils.h"
#include "src/master/metrics/metrics_collector.h"
#include "stub.h"

using namespace kv_cache_manager;

static_assert(std::is_nothrow_move_constructible_v<LocationSpec>);
static_assert(std::is_nothrow_move_assignable_v<LocationSpec>);
static_assert(std::is_nothrow_move_constructible_v<CacheLocation>);
static_assert(std::is_nothrow_move_assignable_v<CacheLocation>);
static_assert(sizeof(LocationSpec) <= 48);

TEST(CacheLocationMoveTest, InternedSpecNameSurvivesConfigAndLocationMoves) {
    auto mutable_info = std::make_shared<InstanceInfo>();
    mutable_info->set_location_spec_infos({LocationSpecInfo("tp0", 1)});
    InstanceInfoConstPtr info = mutable_info;
    const uint32_t name_id = SpecNameTable::Default().Intern(info->location_spec_infos().front().name());
    std::weak_ptr<const InstanceInfo> weak_info = info;

    LocationSpec spec;
    spec.set_name_id(name_id);
    spec.set_uri("event_report://node/mem?size=1");
    LocationSpec copy = spec;
    EXPECT_EQ(&spec.name(), &copy.name());
    LocationSpec moved = std::move(spec);
    EXPECT_EQ(0u, spec.name_id());
    EXPECT_TRUE(spec.name().empty());
    EXPECT_EQ("tp0", moved.name());

    mutable_info.reset();
    info.reset();
    EXPECT_TRUE(weak_info.expired());
    EXPECT_EQ("tp0", moved.name());
    EXPECT_EQ("tp0", copy.name());

    CacheLocation location;
    location.push_location_spec(std::move(moved));
    EXPECT_TRUE(moved.name().empty());
    CacheLocation restored;
    ASSERT_TRUE(restored.FromJsonString(location.ToJsonString()));
    ASSERT_EQ(1u, restored.SpecCount());
    EXPECT_EQ("tp0", restored.SpecName(0));
}

TEST(CacheLocationMoveTest, RedisSpecNameInterningPreservesJson) {
    CacheLocation original("event-id",
                           CLS_SERVING,
                           DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                           1,
                           {LocationSpec("tp0", "event_report://node/mem?size=1")});
    CacheLocation first;
    CacheLocation second;
    const std::string json = original.ToJsonString();
    ASSERT_TRUE(first.FromJsonString(json));
    ASSERT_TRUE(second.FromJsonString(json));
    EXPECT_EQ(json, first.ToJsonString());
    EXPECT_EQ(&original.SpecName(0), &first.SpecName(0));
    EXPECT_EQ(&first.SpecName(0), &second.SpecName(0));

    const FieldMap fields{{PROPERTY_LOCATION_PREFIX + std::string("event-id"), json}};
    CacheLocationMap recovered;
    ASSERT_EQ(EC_OK, RedisLocationCodec{}.DeserializeFieldMap(fields, recovered, nullptr));
    EXPECT_EQ(&first.SpecName(0), &recovered.at("event-id")->SpecName(0));

    CacheLocation legacy;
    legacy.push_location_spec(LocationSpec("stale", "uri"));
    ASSERT_TRUE(legacy.FromJsonString(R"({"id":"legacy"})"));
    EXPECT_FALSE(legacy.HasSpecs());
}

TEST(CacheLocationMoveTest, SpecNameTableKeepsAddressesAcrossChunks) {
    SpecNameTable &names = SpecNameTable::Default();
    EXPECT_EQ(0u, names.Intern(""));
    EXPECT_TRUE(names.Resolve(0).empty());
    EXPECT_TRUE(names.Resolve(std::numeric_limits<uint32_t>::max()).empty());
    const std::string long_name(64 * 1024 + 1, 'n');
    const uint32_t id = names.Intern(long_name);
    const std::string *const stored = &names.Resolve(id);
    for (size_t i = 0; i < 1024; ++i) {
        const std::string name = "chunk-name-" + std::to_string(i);
        ASSERT_EQ(name, names.Resolve(names.Intern(name)));
    }
    EXPECT_EQ(id, names.Intern(long_name));
    EXPECT_EQ(stored, &names.Resolve(id));
    EXPECT_EQ(long_name, *stored);
}

TEST(CacheLocationMoveTest, SpecNameTableConcurrentMissesAndHits) {
    SpecNameTable &names = SpecNameTable::Default();
    constexpr size_t kThreadCount = 8;
    std::vector<uint32_t> ids(kThreadCount);
    std::atomic<size_t> ready{0};
    std::atomic<bool> start{false};
    std::atomic<size_t> mismatches{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);
    for (size_t i = 0; i < kThreadCount; ++i) {
        threads.emplace_back([&, i] {
            ready.fetch_add(1);
            while (!start.load()) {
                std::this_thread::yield();
            }
            const uint32_t id = names.Intern("concurrent-spec");
            const std::string *const stored = &names.Resolve(id);
            for (size_t j = 0; j < 1000; ++j) {
                const std::string name = "concurrent-" + std::to_string(j);
                if (names.Resolve(names.Intern(name)) != name || names.Intern("concurrent-spec") != id ||
                    &names.Resolve(id) != stored || *stored != "concurrent-spec") {
                    mismatches.fetch_add(1);
                }
            }
            ids[i] = id;
        });
    }
    while (ready.load() != kThreadCount) {
        std::this_thread::yield();
    }
    start.store(true);
    for (std::thread &thread : threads) {
        thread.join();
    }
    EXPECT_EQ(0u, mismatches.load());
    ASSERT_NE(0u, ids.front());
    for (uint32_t id : ids) {
        EXPECT_EQ(ids.front(), id);
    }
}

TEST(CacheLocationMoveTest, SetAndMoveLocationSpecsTransferUriStorage) {
    const std::string prefix = "file://move-test:8080/mem?payload=";
    const std::string first_uri = prefix + std::string(128, 'a'), second_uri = prefix + std::string(128, 'b');
    std::vector<LocationSpec> specs{{"tp0", first_uri}, {"tp1", second_uri}};
    const char *const original_uri = specs.front().uri().data();
    CacheLocation location;
    location.set_location_specs(std::move(specs));
    ASSERT_EQ(2u, location.SpecCount());
    std::string scratch;
    ASSERT_EQ(original_uri, location.SpecUriView(0, scratch).data());
    EXPECT_EQ(first_uri, location.SpecUriString(0));
    EXPECT_EQ(second_uri, location.SpecUriString(1));

    CacheLocation moved(std::move(location));
    ASSERT_EQ(2u, moved.SpecCount());
    EXPECT_EQ(original_uri, moved.SpecUriView(0, scratch).data());
    EXPECT_EQ(first_uri, moved.SpecUriString(0));
    EXPECT_EQ(second_uri, moved.SpecUriString(1));
    EXPECT_EQ("tp0", moved.SpecName(0));
    EXPECT_EQ("tp1", moved.SpecName(1));
}

TEST(CacheLocationMoveTest, ValidatedTotalSizeHintFollowsLocationSpecs) {
    CacheLocation location;
    std::uint64_t size = 0;
    EXPECT_FALSE(location.GetValidatedTotalSize(size));
    EXPECT_FALSE(location.HasValidatedLocationSpecs());

    location.set_location_specs({LocationSpec("tp0", "event_report://size-hint:8080/mem?size=17")});
    location.set_validated_total_size(17);
    ASSERT_TRUE(location.GetValidatedTotalSize(size));
    EXPECT_TRUE(location.HasValidatedLocationSpecs());
    EXPECT_EQ(17u, size);

    CacheLocation copied = location;
    size = 0;
    ASSERT_TRUE(copied.GetValidatedTotalSize(size));
    EXPECT_EQ(17u, size);

    copied.set_location_specs({LocationSpec("tp0", "event_report://size-hint:8080/mem?size=23")});
    EXPECT_FALSE(copied.GetValidatedTotalSize(size));
    EXPECT_FALSE(copied.HasValidatedLocationSpecs());
    copied.set_validated_total_size(23);
    CacheLocation moved = std::move(copied);
    ASSERT_TRUE(moved.GetValidatedTotalSize(size));
    EXPECT_EQ(23u, size);

    CacheLocation restored;
    ASSERT_TRUE(restored.FromJsonString(moved.ToJsonString()));
    EXPECT_FALSE(restored.GetValidatedTotalSize(size));
    EXPECT_FALSE(restored.HasValidatedLocationSpecs());

    moved.push_location_spec(LocationSpec("tp1", "event_report://size-hint:8080/mem?size=29"));
    EXPECT_FALSE(moved.GetValidatedTotalSize(size));
    EXPECT_FALSE(moved.HasValidatedLocationSpecs());

    moved.set_validated_total_size(static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1);
    ASSERT_TRUE(moved.GetValidatedTotalSize(size));
    EXPECT_EQ(static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) + 1, size);
    moved.set_validated_total_size((std::uint64_t{1} << 48) - 2);
    ASSERT_TRUE(moved.GetValidatedTotalSize(size));
    EXPECT_EQ((std::uint64_t{1} << 48) - 2, size);
    moved.set_validated_total_size((std::uint64_t{1} << 48) - 1);
    EXPECT_FALSE(moved.GetValidatedTotalSize(size));
}

TEST(CacheLocationMoveTest, RedisIdInterningAndCharge) {
    CacheLocation owned;
    owned.set_id("shared");
    CacheLocation shared;
    bool retained = false;
    InternedLocationId id = LocationIdInterner::Default().Intern("shared", &retained);
    shared.set_id(std::move(id), retained);
    EXPECT_EQ(sizeof(std::string) + sizeof(void *) * 2, owned.EstimateMemUsage() - shared.EstimateMemUsage());
    CacheLocation long_shared;
    id = LocationIdInterner::Default().Intern(std::string(80, 'x'), &retained);
    long_shared.set_id(std::move(id), retained);
    EXPECT_EQ(80u - std::string("shared").size(), long_shared.EstimateMemUsage() - shared.EstimateMemUsage());
    CacheLocation long_owned;
    long_owned.set_id(std::string(80, 'x'));
    EXPECT_EQ(sizeof(std::string) + sizeof(void *) * 2 + long_owned.id().capacity() + 1 - long_owned.id().size(),
              long_owned.EstimateMemUsage() - long_shared.EstimateMemUsage());
    CacheLocationMap first;
    CacheLocationMap second;
    PropertyMap properties;
    const FieldMap fields{
        {PROPERTY_LOCATION_PREFIX + std::string("shared"),
         CacheLocation("shared", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, 1, {})
             .ToJsonString()}};
    ASSERT_EQ(EC_OK, RedisLocationCodec{}.DeserializeFieldMap(fields, first, nullptr));
    ASSERT_EQ(EC_OK, RedisLocationCodec{}.DeserializeFieldMap(fields, second, &properties));
    ASSERT_EQ(1u, first.size());
    ASSERT_EQ(1u, second.size());
    EXPECT_EQ(&first.at("shared")->id(), &second.at("shared")->id());
    EXPECT_EQ("shared", first.at("shared")->id());
    EXPECT_EQ(CLS_SERVING, second.at("shared")->status());

    const FieldMap random_fields{
        {PROPERTY_LOCATION_PREFIX + std::string("random01"),
         CacheLocation("random01", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, 1, {}).ToJsonString()}};
    CacheLocationMap random_first;
    CacheLocationMap random_second;
    ASSERT_EQ(EC_OK, RedisLocationCodec{}.DeserializeFieldMap(random_fields, random_first, nullptr));
    ASSERT_EQ(EC_OK, RedisLocationCodec{}.DeserializeFieldMap(random_fields, random_second, nullptr));
    EXPECT_NE(&random_first.at("random01")->id(), &random_second.at("random01")->id());

    CacheLocation unknown_status;
    ASSERT_TRUE(unknown_status.FromJsonString("{\"status\":259,\"location_specs\":[]}"));
    EXPECT_EQ(259, static_cast<int>(unknown_status.status()));

    LocationIdInterner bounded;
    const size_t overflow_shard = std::hash<std::string>{}("overflow") & 15;
    std::vector<InternedLocationId> live_ids;
    live_ids.reserve(4096);
    for (int i = 0; live_ids.size() < 4096 && i < 1000000; ++i) {
        const std::string candidate = "key" + std::to_string(i);
        if ((std::hash<std::string>{}(candidate)&15) == overflow_shard) {
            live_ids.push_back(bounded.Intern(candidate, nullptr));
        }
    }
    ASSERT_EQ(4096u, live_ids.size());
    InternedLocationId overflow_id = bounded.Intern("overflow", &retained);
    EXPECT_FALSE(retained);
    CacheLocation overflow;
    overflow.set_id(std::move(overflow_id), retained);
    EXPECT_EQ(owned.EstimateMemUsage() + 2, overflow.EstimateMemUsage());
}

TEST(CacheLocationMoveTest, ChargeTracksRetainedSpecAndUriCapacity) {
    const std::string uri(80, 'u');
    CacheLocation compact;
    compact.push_location_spec(LocationSpec("tp0", uri));

    std::vector<LocationSpecEntry> entries;
    entries.reserve(3);
    entries.push_back({compact.SpecNameId(0), uri});
    const size_t single_extra = (entries.capacity() - compact.SpecCount()) * sizeof(LocationSpecEntry);
    CacheLocation reserved;
    reserved.set_spec_storage(CreateLocationSpecStorage(std::move(entries)));
    ASSERT_EQ(compact.SpecCount(), reserved.SpecCount());
    EXPECT_EQ(compact.EstimateMemUsage() + single_extra, reserved.EstimateMemUsage());

    std::string reserved_uri = uri;
    reserved_uri.reserve(256);
    CacheLocation expanded_uri;
    expanded_uri.push_location_spec(LocationSpec(compact.SpecName(0), std::move(reserved_uri)));
    EXPECT_EQ(compact.SpecUriString(0), expanded_uri.SpecUriString(0));
    EXPECT_GT(expanded_uri.EstimateMemUsage(), compact.EstimateMemUsage());

    compact.push_location_spec(LocationSpec("tp1", uri));
    std::vector<LocationSpecEntry> pair{{compact.SpecNameId(0), uri}, {compact.SpecNameId(1), uri}};
    pair.reserve(3);
    const size_t extra = (pair.capacity() - compact.SpecCount()) * sizeof(LocationSpecEntry);
    reserved.set_spec_storage(CreateLocationSpecStorage(std::move(pair)));
    EXPECT_EQ(compact.EstimateMemUsage() + extra, reserved.EstimateMemUsage());
}

TEST(CacheLocationMoveTest, ConcurrentRedisIdInterning) {
    std::vector<InternedLocationId> ids(16);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < ids.size(); ++i) {
        threads.emplace_back([&, i] { ids[i] = LocationIdInterner::Default().Intern("event_location", nullptr); });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    for (const auto &id : ids) {
        EXPECT_EQ(ids.front(), id);
    }
}

TEST(CacheLocationMoveTest, PackedSpecCountRoundTrip) {
    CacheLocation location;
    location.set_spec_size(65535);
    EXPECT_EQ(65535u, location.spec_size());
    ASSERT_TRUE(location.FromJsonString(location.ToJsonString()));
    EXPECT_EQ(65535u, location.spec_size());

    std::vector<LocationSpec> specs(65536);
    location.set_location_specs(std::move(specs));
    EXPECT_EQ(65535u, location.spec_size());
    location.set_spec_size(location.SpecCount());
    EXPECT_EQ(65536u, location.spec_size());

    CacheLocation restored;
    ASSERT_TRUE(restored.FromJsonString(location.ToJsonString()));
    EXPECT_EQ(65536u, restored.spec_size());
    EXPECT_FALSE(restored.FromJsonString("{\"spec_size\":65536,\"location_specs\":[]}"));
}

namespace {
// Helper class to create test data
class MetaSearcherTestHelper {
public:
    static LocationSpec CreateLocationSpec(const std::string &name = "", const std::string &uri = "") {
        LocationSpec spec(name, uri);
        return spec;
    }

    static CacheLocationConstPtr CreateCacheLocation(DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_NFS,
                                                     size_t spec_size = 1,
                                                     const std::vector<LocationSpec> &specs = {}) {
        return std::make_shared<CacheLocation>(type, spec_size, specs);
    }

    static std::map<std::string, std::string> SpecUris(const CacheLocation &location) {
        std::map<std::string, std::string> uris;
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            uris[location.SpecName(i)] = location.SpecUriString(i);
        }
        return uris;
    }

    static std::vector<LocationSpec> CreateDefaultLocationSpecs() {
        LocationSpec spec = CreateLocationSpec();
        return {spec};
    }
};

CheckLocDataExistFunc dummy_check_loc_data_exist = [](const CacheLocation &) -> bool { return true; };
SubmitDelReqFunc dummy_submit_del_req = [](const std::vector<std::int64_t> &,
                                           const std::vector<std::vector<std::string>> &,
                                           const std::vector<std::vector<std::string>> &,
                                           bool) -> void {};

class FaultyTargetedLocationBackend : public MetaLocalBackend {
public:
    void SetFailedKey(KeyType key) { failed_key_ = key; }

    std::vector<std::vector<ErrorCode>>
    GetLocationsWithKeyStatus(RequestContext *request_context,
                              const KeyTypeVec &keys,
                              const LocationIdsPerKey &location_ids,
                              LocationsPerKey &out_locations,
                              std::vector<ErrorCode> &out_key_error_codes) noexcept override {
        auto results = MetaLocalBackend::GetLocationsWithKeyStatus(
            request_context, keys, location_ids, out_locations, out_key_error_codes);
        if (!failed_key_.has_value()) {
            return results;
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == failed_key_.value()) {
                out_key_error_codes[i] = EC_ERROR;
                results[i].assign(location_ids[i].size(), EC_ERROR);
                out_locations[i].assign(location_ids[i].size(), CacheLocationConstPtr{});
            }
        }
        return results;
    }

private:
    std::optional<KeyType> failed_key_;
};

class CommitThenFailUpsertBackend : public MetaLocalBackend {
public:
    void SetFailUpsert(bool fail_upsert) { fail_upsert_ = fail_upsert; }

    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        auto results = MetaLocalBackend::Upsert(request_context, keys, locations, properties);
        if (fail_upsert_) {
            for (auto &result : results) {
                result = EC_ERROR;
            }
        }
        return results;
    }

private:
    bool fail_upsert_ = false;
};

class RollbackFaultBackend : public MetaLocalBackend {
public:
    void SetFailUpsert(bool fail_upsert) { fail_upsert_ = fail_upsert; }
    void SetFailSync(bool fail_sync) { fail_sync_ = fail_sync; }
    void SetGetLocationsFailedKey(std::optional<KeyType> key) { get_locations_failed_key_ = key; }

    std::vector<ErrorCode> Upsert(RequestContext *request_context,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        auto results = MetaLocalBackend::Upsert(request_context, keys, locations, properties);
        if (fail_upsert_) {
            for (auto &result : results) {
                result = EC_ERROR;
            }
        }
        return results;
    }

    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *request_context,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &location_ids,
                                                     LocationsPerKey &out_locations) noexcept override {
        auto results = MetaLocalBackend::GetLocations(request_context, keys, location_ids, out_locations);
        if (!get_locations_failed_key_.has_value()) {
            return results;
        }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == get_locations_failed_key_.value()) {
                for (auto &ec : results[i]) {
                    ec = EC_ERROR;
                }
                out_locations[i].clear();
            }
        }
        return results;
    }

    bool Sync(const KeyTypeVec & /*keys*/) noexcept override { return !fail_sync_; }

private:
    bool fail_upsert_ = false;
    bool fail_sync_ = false;
    std::optional<KeyType> get_locations_failed_key_;
};

class LifetimeDeleteBackend : public MetaLocalBackend {
public:
    std::optional<KeyType> failed_key;
    size_t target_reads = 0;

    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *ctx,
                                                     const KeyTypeVec &keys,
                                                     const LocationIdsPerKey &ids,
                                                     LocationsPerKey &locations) noexcept override {
        target_reads += keys.size();
        return MetaLocalBackend::GetLocations(ctx, keys, ids, locations);
    }

    std::vector<ErrorCode>
    DeleteLocations(RequestContext *ctx, const KeyTypeVec &keys, const LocationIdsPerKey &ids) noexcept override {
        std::vector<ErrorCode> results(keys.size(), EC_OK);
        for (size_t i = 0; i < keys.size(); ++i) {
            results[i] =
                failed_key == keys[i] ? EC_ERROR : MetaLocalBackend::DeleteLocations(ctx, {keys[i]}, {ids[i]}).front();
        }
        return results;
    }
};

class MaintenanceBarrierBackend : public MetaLocalBackend {
public:
    void QueueReplacement(KeyType key, CacheLocationConstPtr location) {
        pending_key_ = key;
        pending_location_ = std::move(location);
    }

    void ResetEvents() {
        events_.clear();
        sync_call_count_ = 0;
    }

    void FailSyncCall(size_t call_index) { fail_sync_call_ = call_index; }
    void SetFailLocationDelete(bool fail) { fail_location_delete_ = fail; }

    const std::vector<std::string> &Events() const { return events_; }

    bool Sync(const KeyTypeVec & /*keys*/) noexcept override {
        events_.push_back("sync");
        ++sync_call_count_;
        if (!pending_location_) {
            return sync_call_count_ != fail_sync_call_;
        }
        CacheLocationMapVector locations(1);
        locations.front().emplace(pending_location_->id(), pending_location_);
        PropertyMapVector properties(1);
        const auto results = MetaLocalBackend::Upsert(nullptr, {pending_key_}, locations, properties);
        pending_location_.reset();
        return results.size() == 1 && results.front() == EC_OK && sync_call_count_ != fail_sync_call_;
    }

    std::vector<std::vector<ErrorCode>> GetLocationsForMaintenance(RequestContext *request_context,
                                                                   const KeyTypeVec &keys,
                                                                   const LocationIdsPerKey &location_ids,
                                                                   LocationsPerKey &out_locations) noexcept override {
        events_.push_back("read");
        return MetaLocalBackend::GetLocationsForMaintenance(request_context, keys, location_ids, out_locations);
    }

    std::vector<ErrorCode> DeleteLocations(RequestContext *request_context,
                                           const KeyTypeVec &keys,
                                           const LocationIdsPerKey &location_ids) noexcept override {
        if (fail_location_delete_) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        return MetaLocalBackend::DeleteLocations(request_context, keys, location_ids);
    }

    std::vector<ErrorCode> DeleteLocationsForMaintenance(RequestContext *request_context,
                                                         const KeyTypeVec &keys,
                                                         const LocationIdsPerKey &location_ids) noexcept override {
        events_.push_back("delete_locations");
        return MetaLocalBackend::DeleteLocationsForMaintenance(request_context, keys, location_ids);
    }

    std::vector<ErrorCode> Delete(RequestContext *request_context, const KeyTypeVec &keys) noexcept override {
        events_.push_back("delete_key");
        return MetaLocalBackend::Delete(request_context, keys);
    }

private:
    KeyType pending_key_{0};
    CacheLocationConstPtr pending_location_;
    std::vector<std::string> events_;
    size_t sync_call_count_{0};
    size_t fail_sync_call_{0};
    bool fail_location_delete_{false};
};

class RecordingGetLocationsBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> GetLocations(RequestContext *request_context,
                                        const KeyTypeVec &keys,
                                        CacheLocationMapVector &out_locations) noexcept override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            requested_key_batches_.push_back(keys);
        }
        return MetaLocalBackend::GetLocations(request_context, keys, out_locations);
    }

    std::vector<ErrorCode> GetLocationValuesCompact(RequestContext *context,
                                                    const KeyType *keys,
                                                    size_t count,
                                                    CompactLocationsPerKey &out) noexcept override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            requested_key_batches_.push_back(keys ? KeyTypeVec(keys, keys + count) : KeyTypeVec{});
        }
        return MetaLocalBackend::GetLocationValuesCompact(context, keys, count, out);
    }

    void ResetReadLog() {
        std::lock_guard<std::mutex> lock(mutex_);
        requested_key_batches_.clear();
    }

    std::vector<KeyTypeVec> RequestedKeyBatches() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return requested_key_batches_;
    }

private:
    mutable std::mutex mutex_;
    std::vector<KeyTypeVec> requested_key_batches_;
};

class PrefixReadBackend : public MetaLocalBackend {
public:
    void SetFailedKey(std::optional<KeyType> key) { failed_key_ = key; }

    void ResetReadCounts() {
        location_value_read_count_.store(0, std::memory_order_relaxed);
        compact_read_count_.store(0, std::memory_order_relaxed);
    }

    size_t LocationValueReadCount() const { return location_value_read_count_.load(std::memory_order_relaxed); }
    size_t CompactReadCount() const { return compact_read_count_.load(std::memory_order_relaxed); }

    std::vector<ErrorCode> GetLocationValues(RequestContext *request_context,
                                             const KeyTypeVec &keys,
                                             LocationsPerKey &out_locations) noexcept override {
        location_value_read_count_.fetch_add(keys.size(), std::memory_order_relaxed);
        auto results = MetaLocalBackend::GetLocationValues(request_context, keys, out_locations);
        InjectFailure(keys.data(), keys.size(), results);
        return results;
    }

    std::vector<ErrorCode> GetLocationValuesCompact(RequestContext *request_context,
                                                    const KeyType *keys,
                                                    size_t key_count,
                                                    CompactLocationsPerKey &out_locations) noexcept override {
        compact_read_count_.fetch_add(key_count, std::memory_order_relaxed);
        auto results = MetaLocalBackend::GetLocationValuesCompact(request_context, keys, key_count, out_locations);
        InjectFailure(keys, key_count, results);
        return results;
    }

private:
    void InjectFailure(const KeyType *keys, size_t key_count, std::vector<ErrorCode> &results) const {
        if (!failed_key_.has_value()) {
            return;
        }
        for (size_t i = 0; i < key_count && i < results.size(); ++i) {
            if (keys[i] == *failed_key_) {
                results[i] = EC_TIMEOUT;
            }
        }
    }

    std::optional<KeyType> failed_key_;
    std::atomic<size_t> location_value_read_count_{0};
    std::atomic<size_t> compact_read_count_{0};
};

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

class MetaSearcherTest : public TESTBASE {
public:
    void SetUp() override {
        meta_indexer_ = CreateMetaIndexer();
        meta_searcher_ =
            std::make_shared<MetaSearcher>(meta_indexer_, dummy_check_loc_data_exist, dummy_submit_del_req);
        request_context_ = std::make_shared<RequestContext>("test_trace_id");
    }

    void TearDown() override {}

    std::shared_ptr<MetaStorageBackendConfig> ConstructMetaStorageBackendConfig() {
        auto meta_storage_backend_config = std::make_shared<MetaStorageBackendConfig>();
        std::string local_path = GetPrivateTestRuntimeDataPath() + "meta_local_backend_file_1";
        meta_storage_backend_config->SetStorageUri("file://" + local_path);
        std::error_code ec;
        bool exists = std::filesystem::exists(local_path, ec);
        EXPECT_FALSE(ec) << local_path; // false means correct
        if (exists) {
            std::remove(local_path.c_str());
        }
        return meta_storage_backend_config;
    }

    std::shared_ptr<MetaIndexer> CreateMetaIndexer(size_t max_key_count = 10000) {
        auto meta_indexer_config = std::make_shared<MetaIndexerConfig>();
        auto backend_config = ConstructMetaStorageBackendConfig();
        meta_indexer_config->SetMetaStorageBackendConfig(backend_config);
        meta_indexer_config->SetMutexShardNum(32);
        meta_indexer_config->SetMaxKeyCount(max_key_count);
        auto indexer = std::make_shared<MetaIndexer>();
        auto ec = indexer->Init(/*instance_id*/ "test", meta_indexer_config);
        if (ec != ErrorCode::EC_OK) {
            KVCM_LOG_ERROR("Init meta indexer failed");
            return nullptr;
        }
        return indexer;
    }

    FaultyTargetedLocationBackend *ReplaceWithFaultyBackend() {
        auto backend_config = ConstructMetaStorageBackendConfig();
        auto faulty_backend = std::make_unique<FaultyTargetedLocationBackend>();
        EXPECT_EQ(EC_OK, faulty_backend->Init("test", backend_config));
        EXPECT_EQ(EC_OK, faulty_backend->Open());
        auto backend_raw = faulty_backend.get();
        meta_indexer_->backend_manager_->persistent_backend_->Close();
        meta_indexer_->backend_manager_->persistent_backend_ = std::move(faulty_backend);
        meta_indexer_->backend_manager_->cache_backend_.reset();
        return backend_raw;
    }

    CommitThenFailUpsertBackend *ReplaceWithCommitThenFailUpsertBackend() {
        auto backend_config = ConstructMetaStorageBackendConfig();
        auto backend = std::make_unique<CommitThenFailUpsertBackend>();
        EXPECT_EQ(EC_OK, backend->Init("test", backend_config));
        EXPECT_EQ(EC_OK, backend->Open());
        auto backend_raw = backend.get();
        meta_indexer_->backend_manager_->persistent_backend_->Close();
        meta_indexer_->backend_manager_->persistent_backend_ = std::move(backend);
        meta_indexer_->backend_manager_->cache_backend_.reset();
        return backend_raw;
    }

    RollbackFaultBackend *ReplaceWithRollbackFaultBackend() {
        auto backend_config = ConstructMetaStorageBackendConfig();
        auto backend = std::make_unique<RollbackFaultBackend>();
        EXPECT_EQ(EC_OK, backend->Init("test", backend_config));
        EXPECT_EQ(EC_OK, backend->Open());
        auto backend_raw = backend.get();
        meta_indexer_->backend_manager_->persistent_backend_->Close();
        meta_indexer_->backend_manager_->persistent_backend_ = std::move(backend);
        meta_indexer_->backend_manager_->cache_backend_.reset();
        return backend_raw;
    }

    MaintenanceBarrierBackend *ReplaceWithMaintenanceBarrierBackend() {
        auto backend_config = ConstructMetaStorageBackendConfig();
        auto backend = std::make_unique<MaintenanceBarrierBackend>();
        EXPECT_EQ(EC_OK, backend->Init("test", backend_config));
        EXPECT_EQ(EC_OK, backend->Open());
        auto backend_raw = backend.get();
        meta_indexer_->backend_manager_->persistent_backend_->Close();
        meta_indexer_->backend_manager_->persistent_backend_ = std::move(backend);
        meta_indexer_->backend_manager_->cache_backend_.reset();
        return backend_raw;
    }

    MaintenanceBarrierBackend *ReplaceWithCachedMaintenanceBarrierBackend() {
        auto *backend = ReplaceWithMaintenanceBarrierBackend();
        auto cache_config = ConstructMetaStorageBackendConfig();
        auto cache = std::make_unique<MetaLocalBackend>();
        EXPECT_EQ(EC_OK, cache->Init("test", cache_config));
        EXPECT_EQ(EC_OK, cache->Open());
        meta_indexer_->backend_manager_->cache_backend_ = std::move(cache);
        meta_indexer_->backend_manager_->recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning,
                                                              std::memory_order_release);
        return backend;
    }

    RecordingGetLocationsBackend *ReplaceWithRecordingGetLocationsBackend() {
        auto backend_config = ConstructMetaStorageBackendConfig();
        auto backend = std::make_unique<RecordingGetLocationsBackend>();
        EXPECT_EQ(EC_OK, backend->Init("test", backend_config));
        EXPECT_EQ(EC_OK, backend->Open());
        auto backend_raw = backend.get();
        meta_indexer_->backend_manager_->persistent_backend_->Close();
        meta_indexer_->backend_manager_->persistent_backend_ = std::move(backend);
        meta_indexer_->backend_manager_->cache_backend_.reset();
        return backend_raw;
    }

    PrefixReadBackend *ReplaceWithPrefixReadBackend() {
        auto backend_config = ConstructMetaStorageBackendConfig();
        auto backend = std::make_unique<PrefixReadBackend>();
        EXPECT_EQ(EC_OK, backend->Init("test", backend_config));
        EXPECT_EQ(EC_OK, backend->Open());
        auto backend_raw = backend.get();
        meta_indexer_->backend_manager_->persistent_backend_->Close();
        meta_indexer_->backend_manager_->persistent_backend_ = std::move(backend);
        meta_indexer_->backend_manager_->cache_backend_.reset();
        return backend_raw;
    }

    std::shared_ptr<MetaIndexer> meta_indexer_;
    std::shared_ptr<MetaSearcher> meta_searcher_;
    std::shared_ptr<RequestContext> request_context_;
    StaticWeightSLPolicy policy_;
};

TEST_F(MetaSearcherTest, TestBatchAddLocation) {
    // 准备测试数据
    MetaSearcher::KeyVector keys = {1, 2, 3};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs);

    CacheLocationVector locations = {location1, location2, location3};

    // 调用BatchAddLocation
    std::vector<MetaSearcher::AddLocationResult> add_results;
    ErrorCode ec = meta_searcher_->BatchAddLocation(request_context_.get(), keys, locations, add_results);

    // 验证结果
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(add_results.size(), keys.size());
    for (const auto &result : add_results) {
        EXPECT_EQ(result.ec, ErrorCode::EC_OK);
        EXPECT_FALSE(result.location_id.empty());
    }

    // 验证添加的位置信息可以被检索到
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (size_t i = 0; i < out_location_maps.size(); ++i) {
        const auto &location_map = out_location_maps[i];
        EXPECT_FALSE(location_map.empty());
        // 每个map应该只有一个location（我们刚添加的）
        EXPECT_EQ(location_map.size(), 1);
        EXPECT_NE(location_map.find(add_results[i].location_id), location_map.end());
    }
}

TEST_F(MetaSearcherTest, BatchAddLocationCountsOnlyValidSizes) {
    const auto storage = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    const std::vector<LocationSpec> specs = {
        LocationSpec("tp0", "tair://pool/1/tp0?size=16"),
        LocationSpec("tp1", "tair://pool/1/tp1"),
        LocationSpec("tp2", "tair://pool/1/tp2?size=invalid"),
    };
    const CacheLocationVector locations = {std::make_shared<CacheLocation>(storage, specs.size(), specs)};
    std::vector<MetaSearcher::AddLocationResult> results;

    ASSERT_EQ(EC_OK, meta_searcher_->BatchAddLocation(request_context_.get(), {1}, locations, results));
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_OK, results[0].ec);
    EXPECT_EQ(16u, meta_indexer_->GetStorageUsageByType(storage));
}

TEST_F(MetaSearcherTest, TestBatchAddLocationReturnsAlignedPartialResults) {
    meta_indexer_->batch_key_size_ = 1;
    meta_indexer_->max_key_count_ = 1;

    MetaSearcher::KeyVector keys = {1001, 1002};
    while (meta_indexer_->GetMutexShardIndex(keys[0]) == meta_indexer_->GetMutexShardIndex(keys[1])) {
        ++keys[1];
    }
    auto location = MetaSearcherTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, MetaSearcherTestHelper::CreateDefaultLocationSpecs());
    CacheLocationVector locations = {location, location};

    std::vector<MetaSearcher::AddLocationResult> add_results;
    const ErrorCode ec = meta_searcher_->BatchAddLocation(request_context_.get(), keys, locations, add_results);

    EXPECT_EQ(ec, ErrorCode::EC_PARTIAL_OK);
    ASSERT_EQ(add_results.size(), keys.size());
    size_t success_count = 0;
    size_t failure_count = 0;
    for (const auto &result : add_results) {
        // 两个 modifier 都已生成 id；失败项的 id 只能用于回滚定位。
        EXPECT_FALSE(result.location_id.empty());
        if (result.ec == ErrorCode::EC_OK) {
            ++success_count;
        } else {
            EXPECT_EQ(result.ec, ErrorCode::EC_NOSPC);
            ++failure_count;
        }
    }
    EXPECT_EQ(success_count, 1);
    EXPECT_EQ(failure_count, 1);

    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, empty_mask, location_maps));
    ASSERT_EQ(location_maps.size(), keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const bool persisted = location_maps[i].find(add_results[i].location_id) != location_maps[i].end();
        EXPECT_EQ(persisted, add_results[i].ec == ErrorCode::EC_OK);
    }
}

TEST_F(MetaSearcherTest, TestBatchAddLocation2) {
    // 准备测试数据
    MetaSearcher::KeyVector keys = {1, 2, 3};

    // 创建CacheLocation对象
    std::vector<LocationSpec> specs1(
        1, MetaSearcherTestHelper::CreateLocationSpec("nfs", "file:///tmp/test1/test.txt?offset=1&length=2&size=3"));
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs1);

    std::vector<LocationSpec> specs2(
        1, MetaSearcherTestHelper::CreateLocationSpec("hf3fs", "hf3fs:///tmp/test1/test.txt?offset=1&length=2&size=4"));
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, specs2);

    std::vector<LocationSpec> specs3(2,
                                     MetaSearcherTestHelper::CreateLocationSpec(
                                         "mooncake", "mooncake:///tmp/test1/test.txt?offset=1&length=2&size=5"));
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, specs3);

    CacheLocationVector locations = {location1, location2, location3};

    // 调用BatchAddLocation
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);

    // 验证结果
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 验证添加的位置信息可以被检索到
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (const auto &location_map : out_location_maps) {
        EXPECT_FALSE(location_map.empty());
        // 每个map应该只有一个location（我们刚添加的）
        EXPECT_EQ(location_map.size(), 1);
    }

    EXPECT_EQ(3, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    EXPECT_EQ(4, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    EXPECT_EQ(10, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
}

TEST_F(MetaSearcherTest, TestBatchMergeLocationSpecsAppendsAndOverwrites) {
    MetaSearcher::KeyVector keys = {10001};
    const std::string location_id = "event_report#mem#127.0.0.1:8080";

    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem")}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_1", "event_report://127.0.0.1:8080/mem")}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem"),
          LocationSpec("full_3", "event_report://127.0.0.1:8080/mem")}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    auto it = location_maps[0].find(location_id);
    ASSERT_NE(location_maps[0].end(), it);
    ASSERT_TRUE(it->second);
    EXPECT_EQ(CacheLocationStatus::CLS_SERVING, it->second->status());
    EXPECT_EQ(3u, it->second->spec_size());

    std::map<std::string, std::string> spec_uris = MetaSearcherTestHelper::SpecUris(*it->second);
    ASSERT_EQ(3u, spec_uris.size());
    EXPECT_EQ("event_report://127.0.0.1:8080/mem", spec_uris["linear_0"]);
    EXPECT_EQ("event_report://127.0.0.1:8080/mem", spec_uris["linear_1"]);
    EXPECT_EQ("event_report://127.0.0.1:8080/mem", spec_uris["full_3"]);
}

TEST_F(MetaSearcherTest, SameReplicaRefreshPreservesCacheKeyMeta) {
    for (const bool replace : {false, true}) {
        const KeyType key = replace ? 10021 : 10020;
        const std::string id = "kvs#event_report_l2#mem#refresh:8080";
        std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge{
            {{id,
              DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
              CLS_SERVING,
              {LocationSpec("tp0", "event_report://refresh:8080/mem?size=7")}}}};
        std::vector<ErrorCode> results;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, merge, results));
        ASSERT_EQ(EC_OK, meta_indexer_->UpdateCacheKeyMeta(request_context_.get(), {key}, "P").ec);
        if (replace) {
            std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> tasks{
                {{id,
                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                  CLS_SERVING,
                  {LocationSpec("tp0", "event_report://refresh:8080/mem?size=9")}}}};
            ASSERT_EQ(EC_OK, meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), {key}, tasks, results));
        } else {
            ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, merge, results));
        }
        CacheLocationMapVector current;
        ASSERT_EQ(EC_OK, meta_indexer_->GetLocations(request_context_.get(), {key}, current).ec);
        EXPECT_EQ("P", current[0].at(id)->cache_key_meta());
    }
}

TEST_F(MetaSearcherTest, TestBatchMergeSingleSpecReplacementCachesValidatedTotalSize) {
    const KeyType key = 10009;
    const std::string location_id = "kvs#event_report_l2#mem#size-hint:8080";
    auto make_tasks = [&location_id](std::uint64_t size) {
        return std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>>{{
            {location_id,
             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
             CacheLocationStatus::CLS_SERVING,
             {LocationSpec("tp0", "event_report://size-hint:8080/mem?size=" + std::to_string(size))}},
        }};
    };

    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, make_tasks(17), per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> checksum_tasks{
        {{location_id, CLS_SERVING, {{"tp0", "0"}}}},
    };
    std::vector<std::vector<ErrorCode>> checksum_results;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), {key}, checksum_tasks, checksum_results));
    ASSERT_TRUE(meta_indexer_->Sync({key}));
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, make_tasks(23), per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    const auto location_it = location_maps[0].find(location_id);
    ASSERT_NE(location_maps[0].end(), location_it);
    ASSERT_TRUE(location_it->second);
    ASSERT_EQ(1u, location_it->second->SpecCount());
    EXPECT_TRUE(location_it->second->HasSpecChecksum(0));
    EXPECT_EQ("0", location_it->second->SpecChecksum(0));
    EXPECT_EQ("event_report://size-hint:8080/mem?size=23", location_it->second->SpecUriString(0));
    std::uint64_t total_size = 0;
    ASSERT_TRUE(location_it->second->GetValidatedTotalSize(total_size));
    EXPECT_EQ(23u, total_size);
    EXPECT_EQ(23u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(MetaSearcherTest, TestBatchMergeValidationHintNeverTrustsRetainedMalformedRecoveredSpec) {
    const KeyType key = 10019;
    const std::string location_id = "kvs#event_report_l2#mem#recovered-hint:8080";
    auto recovered = std::make_shared<CacheLocation>(
        location_id,
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
        1,
        std::vector<LocationSpec>{LocationSpec("broken", "event_report://recovered-hint:not-a-port/mem?size=9")});
    recovered->set_cache_key_meta("producer");
    auto user_data = std::make_shared<KvMetaObjectUserData>();
    user_data->userdata1 = 17;
    recovered->set_object_user_data(user_data);
    CacheLocationMapVector recovered_maps(1);
    recovered_maps[0].emplace(location_id, std::move(recovered));
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, recovered_maps, properties).ec);

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("fresh", "event_report://recovered-hint:8080/mem?size=3")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, tasks, per_key_ec));

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    const auto &partially_repaired = location_maps[0].at(location_id);
    ASSERT_TRUE(partially_repaired);
    EXPECT_EQ(location_id, partially_repaired->id());
    EXPECT_EQ("producer", partially_repaired->cache_key_meta());
    ASSERT_TRUE(partially_repaired->object_user_data());
    EXPECT_EQ(17, partially_repaired->object_user_data()->userdata1);
    EXPECT_FALSE(partially_repaired->HasValidatedLocationSpecs());
    std::string_view version;
    EXPECT_FALSE(SnapshotUriUtils::InspectSnapshotUriForVisibility(
        partially_repaired->SpecUriString(0), version, partially_repaired->HasValidatedLocationSpecs()));

    // Replacing the only malformed retained spec leaves a fully validated
    // final vector. The proof may then be restored for subsequent queries.
    tasks[0][0].specs = {LocationSpec("broken", "event_report://recovered-hint:8080/mem?size=5")};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, tasks, per_key_ec));
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    const auto &repaired = location_maps[0].at(location_id);
    ASSERT_TRUE(repaired->HasValidatedLocationSpecs());
    std::uint64_t total_size = 0;
    ASSERT_TRUE(repaired->GetValidatedTotalSize(total_size));
    EXPECT_EQ(8u, total_size);
    for (size_t i = 0; i < repaired->SpecCount(); ++i) {
        EXPECT_TRUE(SnapshotUriUtils::InspectSnapshotUriForVisibility(repaired->SpecUriString(i), version, true));
    }
}

TEST_F(MetaSearcherTest, TestBatchMergeFlatTasksPreservesPerKeyRangesAndValidatesOffsets) {
    const MetaSearcher::KeyVector keys{10010, 10011};
    auto make_task = [](std::string location_id, std::string spec_name) {
        return MetaSearcher::MergeLocationSpecsTask{
            std::move(location_id),
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec(std::move(spec_name), "event_report://flat-task:8080/mem?size=1")},
        };
    };
    std::vector<MetaSearcher::MergeLocationSpecsTask> flat_tasks;
    MetaSearcher::MergeLocationSpecsTask inline_task{
        {},
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
        CacheLocationStatus::CLS_SERVING,
        {},
    };
    const InternedLocationId borrowed_location_id =
        LocationIdInterner::Default().Intern(std::string(513, 'a'), &inline_task.location_id_retained);
    ASSERT_FALSE(inline_task.location_id_retained);
    inline_task.borrowed_interned_location_id = &borrowed_location_id;
    inline_task.PushReportEventSpec(LocationSpec("tp0", "event_report://flat-task:8080/mem?size=1"), 1);
    inline_task.prevalidated_total_size = MetaSearcher::PrevalidatedTotalSize(1);
    ASSERT_TRUE(inline_task.specs.empty());
    ASSERT_TRUE(inline_task.inline_spec.has_value());
    EXPECT_EQ(1, borrowed_location_id.use_count());
    flat_tasks.push_back(std::move(inline_task));
    flat_tasks.push_back(make_task("kvs#event_report_l2#mem#flat-b:8080", "tp0"));
    flat_tasks.push_back(make_task("kvs#event_report_l2#disk#flat-b:8080", "tp1"));

    std::vector<ErrorCode> per_key_ec;
    int64_t location_delta = 0;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecsFlat(
                  request_context_.get(), keys, {0, 1, 3}, flat_tasks, per_key_ec, nullptr, &location_delta));
    EXPECT_EQ(3, location_delta);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), per_key_ec);
    EXPECT_EQ(2, borrowed_location_id.use_count());
    EXPECT_EQ("tp0", flat_tasks[0].SpecAt(0).name());
    EXPECT_TRUE(flat_tasks[0].SpecAt(0).uri().empty());
    EXPECT_EQ("tp0", flat_tasks[1].SpecAt(0).name());
    EXPECT_FALSE(flat_tasks[1].SpecAt(0).uri().empty());

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(2u, location_maps.size());
    EXPECT_EQ(1u, location_maps[0].size());
    EXPECT_EQ(2u, location_maps[1].size());
    ASSERT_TRUE(location_maps[0].count(*borrowed_location_id));
    const CacheLocationConstPtr &stored = location_maps[0].at(*borrowed_location_id);
    CacheLocation parsed;
    ASSERT_TRUE(parsed.FromJsonString(stored->ToJsonString()));
    EXPECT_EQ(stored->EstimateMemUsage(), parsed.EstimateMemUsage());

    EXPECT_EQ(
        EC_BADARGS,
        meta_searcher_->BatchMergeLocationSpecsFlat(request_context_.get(), keys, {0, 2, 1}, flat_tasks, per_key_ec));
    EXPECT_EQ(
        EC_BADARGS,
        meta_searcher_->BatchMergeLocationSpecsFlat(request_context_.get(), keys, {0, 1, 2}, flat_tasks, per_key_ec));
}

TEST_F(MetaSearcherTest, TestBatchMergeFusedRmwTracksNewKeysAndCapacity) {
    meta_indexer_->max_key_count_ = 1;
    const KeyType existing_key = 10022;
    const KeyType rejected_key = 10023;
    const std::string location_a = "kvs#event_report_l2#mem#capacity-a:8080";
    const std::string location_b = "kvs#event_report_l2#disk#capacity-a:8080";
    auto make_task = [](const std::string &location_id, const std::string &name, const std::string &uri) {
        return MetaSearcher::MergeLocationSpecsTask{location_id,
                                                    DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                    CacheLocationStatus::CLS_SERVING,
                                                    {LocationSpec(name, uri)}};
    };

    std::vector<ErrorCode> per_key_ec;
    auto task_a = make_task(location_a, "tp0", "event_report://capacity-a:8080/mem?size=3");
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {existing_key}, {{task_a}}, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    ASSERT_EQ(1u, meta_indexer_->GetKeyCount());

    // A new target location under an existing key must not consume another
    // key-count slot, even though the targeted read returns EC_NOENT for that
    // location.
    auto task_b = make_task(location_b, "tp1", "event_report://capacity-a:8080/disk?size=5");
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {existing_key}, {{task_b}}, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    EXPECT_EQ(1u, meta_indexer_->GetKeyCount());

    // Updating an existing target also remains admissible at capacity.
    task_a.specs = {LocationSpec("tp0", "event_report://capacity-a:8080/mem?size=7")};
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {existing_key}, {{task_a}}, per_key_ec));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    EXPECT_EQ(1u, meta_indexer_->GetKeyCount());

    EXPECT_NE(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {rejected_key}, {{task_a}}, per_key_ec));
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOSPC}), per_key_ec);
    EXPECT_EQ(1u, meta_indexer_->GetKeyCount());

    // A capacity failure for a new key must not reject an existing-key
    // update that happens to share the same internal upsert batch. The old
    // two-phase path admitted the existing update in its merge phase.
    task_a.specs = {LocationSpec("tp0", "event_report://capacity-a:8080/mem?size=9")};
    const auto rejected_task = make_task(location_a, "tp0", "event_report://capacity-rejected:8080/mem?size=4");
    EXPECT_EQ(EC_PARTIAL_OK,
              meta_searcher_->BatchMergeLocationSpecs(
                  request_context_.get(), {existing_key, rejected_key}, {{task_a}, {rejected_task}}, per_key_ec));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}), per_key_ec);
    EXPECT_EQ(1u, meta_indexer_->GetKeyCount());

    std::vector<CacheLocationMap> locations;
    BlockMask mask;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchGetLocation(request_context_.get(), {existing_key, rejected_key}, mask, locations));
    ASSERT_EQ(2u, locations.size());
    EXPECT_EQ(2u, locations[0].size());
    ASSERT_TRUE(locations[0].at(location_a));
    EXPECT_NE(std::string::npos, locations[0].at(location_a)->SpecUriString(0).find("size=9"));
    EXPECT_TRUE(locations[1].empty());
    EXPECT_EQ(14u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(MetaSearcherTest, TestBatchMergeLocationSpecsNormalizesLegacyDuplicateNamesInPlace) {
    const MetaSearcher::KeyVector keys = {10015};
    const auto seed =
        std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                        3,
                                        std::vector<LocationSpec>{
                                            LocationSpec("z", "event_report://legacy:8080/mem?source=first"),
                                            LocationSpec("a", "event_report://legacy:8080/mem?source=untouched"),
                                            LocationSpec("z", "event_report://legacy:8080/mem?source=last"),
                                        });
    std::vector<MetaSearcher::AddLocationResult> add_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchAddLocation(request_context_.get(), keys, CacheLocationVector{seed}, add_results));
    ASSERT_EQ(1u, add_results.size());
    ASSERT_EQ(EC_OK, add_results[0].ec);

    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
        {add_results[0].location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("b", "event_report://legacy:8080/mem?source=new")}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    const CacheLocation &stored = *location_maps[0].at(add_results[0].location_id);
    ASSERT_EQ(3u, stored.SpecCount());
    EXPECT_EQ("a", stored.SpecName(0));
    EXPECT_EQ("b", stored.SpecName(1));
    EXPECT_EQ("z", stored.SpecName(2));
    EXPECT_EQ("event_report://legacy:8080/mem?source=last", stored.SpecUriString(2));
}

TEST_F(MetaSearcherTest, TestPrefixMatchWithMambaByHostSupportsMultiwordSpecsAndLocationUnion) {
    const MetaSearcher::KeyVector keys = {10030, 10031, 10032, 10033};
    const std::string host = "mamba-host:8080";
    std::vector<std::string> full_names;
    std::vector<std::string> state_names;
    for (std::size_t i = 0; i < 70; ++i) {
        full_names.push_back("full_spec_" + std::to_string(i));
    }
    for (std::size_t i = 0; i < 5; ++i) {
        state_names.push_back("state_spec_" + std::to_string(i));
    }
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", full_names),
        LocationSpecGroup("L1", state_names),
    };

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks(keys.size());
    for (std::size_t key_index = 0; key_index < keys.size(); ++key_index) {
        std::vector<LocationSpec> l1_specs;
        std::vector<LocationSpec> l2_specs;
        auto append_spec = [&](const std::string &name, std::size_t ordinal) {
            LocationSpec spec(name, "event_report://" + host + "/mem?name=" + name);
            (ordinal % 2 == 0 ? l1_specs : l2_specs).push_back(std::move(spec));
        };
        for (std::size_t i = 0; i < full_names.size(); ++i) {
            // The fourth key terminates the full-prefix by omitting one bit in
            // the second uint64_t word.
            if (key_index == 3 && i == 69) {
                continue;
            }
            append_spec(full_names[i], i);
        }
        if (key_index != 1) {
            for (std::size_t i = 0; i < state_names.size(); ++i) {
                append_spec(state_names[i], full_names.size() + i);
            }
        }
        tasks[key_index].push_back({"kvs#event_report_l1p5#mem#" + host,
                                    DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                    CacheLocationStatus::CLS_SERVING,
                                    std::move(l1_specs)});
        tasks[key_index].push_back({"kvs#event_report_l2#mem#" + host,
                                    DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                    CacheLocationStatus::CLS_SERVING,
                                    std::move(l2_specs)});
    }

    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK}), per_key_ec);

    std::vector<MetaSearcher::HostCacheMatch> matches;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(), keys, false, {"mem"}, groups, matches));
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ(host, matches[0].host_ip_port);
    EXPECT_EQ(3, matches[0].local);

    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(), keys, true, {"mem"}, groups, matches));
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ(host, matches[0].host_ip_port);
    EXPECT_EQ(1, matches[0].local);
}

TEST_F(MetaSearcherTest, TestMambaIgnoresOtherGroupsAndPreservesFullAndStateRequirements) {
    const MetaSearcher::KeyVector keys = {120100, 120101, 120102, 120103, 120104, 120105};
    const std::string host = "mamba-extra-groups:80";
    const std::vector<std::vector<std::string>> specs_by_key = {
        {"fa", "fb", "la", "lb"},      // Complete checkpoint, no W/X data.
        {"fa", "fb", "w", "x"},        // W/X cannot replace the L state.
        {"fa", "fb", "la", "w"},       // One L group is still missing.
        {"fa", "fb", "la", "lb"},      // Last complete checkpoint before the F gap.
        {"fa", "la", "lb", "w", "x"},  // W/X cannot replace a missing F spec.
        {"fa", "fb", "la", "lb", "w"}, // Complete data after the F gap cannot extend the prefix.
    };
    CacheLocationMapVector locations(keys.size());
    const std::string id = "kvs#event_report_l1p5#mem#" + host;
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<LocationSpec> specs;
        for (const auto &name : specs_by_key[i]) {
            specs.emplace_back(name, "event_report://" + host + "/mem");
        }
        locations[i][id] = std::make_shared<CacheLocation>(
            id, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, specs.size(), specs);
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, locations, properties).ec);

    const std::vector<LocationSpecGroup> fl_groups = {
        LocationSpecGroup("F3", {"fa", "fb"}),
        LocationSpecGroup("L0", {"la"}),
        LocationSpecGroup("L1", {"lb"}),
    };
    struct Case {
        MetaSearcher::KeyVector keys;
        bool eagle;
        int64_t expected;
    };
    const std::vector<Case> cases = {
        {keys, false, 4},
        {keys, true, 1},
        {{keys[0], keys[1], keys[2]}, false, 1},
        {{keys[4]}, false, 0},
    };
    for (size_t extra_groups : {0u, 1u, 2u}) {
        SCOPED_TRACE(extra_groups);
        auto groups = fl_groups;
        if (extra_groups >= 1) {
            groups.emplace_back("W4", std::vector<std::string>{"w"});
        }
        if (extra_groups >= 2) {
            groups.emplace_back("X5", std::vector<std::string>{"x"});
        }
        for (const auto &test : cases) {
            SCOPED_TRACE(test.keys.size());
            SCOPED_TRACE(test.eagle);
            for (size_t top_k : {0u, 1u}) {
                SCOPED_TRACE(top_k);
                std::vector<MetaSearcher::HostCacheMatch> matches;
                ASSERT_EQ(
                    EC_OK,
                    meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                               test.keys,
                                                               test.eagle,
                                                               {"mem"},
                                                               groups,
                                                               matches,
                                                               nullptr,
                                                               top_k,
                                                               {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}));
                if (test.expected == 0) {
                    EXPECT_TRUE(matches.empty());
                } else {
                    ASSERT_EQ(1u, matches.size());
                    EXPECT_EQ(host, matches[0].host_ip_port);
                    EXPECT_EQ(test.expected, matches[0].local);
                    EXPECT_EQ(test.expected, matches[0].global);
                }
            }
        }
    }
}

TEST_F(MetaSearcherTest, TestMambaStillRequiresFullAndLinearGroupsWithOtherGroupsPresent) {
    const std::vector<std::vector<LocationSpecGroup>> invalid_groups = {
        {},
        {LocationSpecGroup("W4", {"w"})},
        {LocationSpecGroup("F3", {"f"}), LocationSpecGroup("W4", {"w"})},
        {LocationSpecGroup("L0", {"l"}), LocationSpecGroup("W4", {"w"})},
        {LocationSpecGroup("F3", {"f"}), LocationSpecGroup("X5", {"x"})},
        {LocationSpecGroup("L0", {"l"}), LocationSpecGroup("X5", {"x"})},
    };
    for (const auto &groups : invalid_groups) {
        for (size_t top_k : {0u, 1u}) {
            std::vector<MetaSearcher::HostCacheMatch> matches;
            EXPECT_EQ(EC_BADARGS,
                      meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                                 {1},
                                                                 false,
                                                                 {},
                                                                 groups,
                                                                 matches,
                                                                 nullptr,
                                                                 top_k,
                                                                 {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}));
            EXPECT_TRUE(matches.empty());
        }
    }
}

TEST_F(MetaSearcherTest, TestSwaWindowsRequireAllSpecsAndAllowShortHistory) {
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"fa", "fb"}),
        LocationSpecGroup("F1", {"fc"}),
        LocationSpecGroup("W0", {"wa", "wb"}),
        LocationSpecGroup("W1", {"wc"}),
    };
    struct Case {
        const char *name;
        size_t full_prefix;
        std::set<size_t> window_blocks; // One-based positions with complete W specs.
        size_t window_size;
        bool eagle;
        int64_t expected;
    };
    const std::vector<Case> cases = {
        {"tail window", 8, {6, 7, 8}, 3, false, 8},
        {"earlier window", 8, {4, 5, 6}, 3, false, 6},
        {"short history", 2, {1, 2}, 3, false, 2},
        {"hole inside window", 8, {6, 8}, 3, false, 0},
        {"window after hole", 8, {1, 2, 4, 5, 6}, 3, false, 6},
        {"full gap limits search", 5, {1, 4, 5, 6}, 3, false, 1},
        {"one block window", 8, {6}, 1, false, 6},
        {"window larger than prompt", 8, {1, 2, 3, 4, 5, 6, 7, 8}, 20, false, 8},
        {"large window with hole", 8, {1, 2, 4, 5, 6, 7, 8}, 20, false, 2},
        {"eagle invalidates tail", 8, {6, 7, 8}, 3, true, 0},
        {"eagle keeps earlier window", 8, {4, 5, 6}, 3, true, 6},
        {"eagle short history", 2, {1, 2}, 3, true, 1},
    };
    size_t case_index = 0;
    for (const auto &test : cases) {
        SCOPED_TRACE(test.name);
        MetaSearcher::KeyVector keys(8);
        std::iota(keys.begin(), keys.end(), 120000 + 8 * case_index++);
        CacheLocationMapVector locations(keys.size());
        const std::string host = "swa:80";
        for (size_t i = 0; i < keys.size(); ++i) {
            // Split specs across same-host L1/L2 locations. An incomplete
            // group is still present: membership alone must not count as a hit.
            for (bool l2 : {false, true}) {
                const auto type = l2 ? DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2
                                     : DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5;
                const std::string id = std::string("kvs#event_report_") + (l2 ? "l2" : "l1p5") + "#mem#" + host;
                std::vector<LocationSpec> specs;
                const auto add = [&](const char *name) { specs.emplace_back(name, "event_report://" + host + "/mem"); };
                add(l2 ? "fb" : "fa");
                if (i < test.full_prefix && !l2) {
                    add("fc");
                }
                add(l2 ? "wb" : "wa");
                if (test.window_blocks.count(i + 1) && l2) {
                    add("wc");
                }
                locations[i][id] = std::make_shared<CacheLocation>(id, CLS_SERVING, type, specs.size(), specs);
            }
        }
        PropertyMapVector properties;
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, locations, properties).ec);
        for (size_t top_k : {0u, 1u}) {
            std::vector<MetaSearcher::HostCacheMatch> matches;
            ASSERT_EQ(EC_OK,
                      meta_searcher_->PrefixMatchWithSwaByHost(request_context_.get(),
                                                               keys,
                                                               test.window_size,
                                                               test.eagle,
                                                               {"mem"},
                                                               groups,
                                                               matches,
                                                               nullptr,
                                                               top_k,
                                                               {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}));
            if (test.expected == 0) {
                EXPECT_TRUE(matches.empty());
            } else {
                ASSERT_EQ(1u, matches.size());
                EXPECT_EQ(host, matches[0].host_ip_port);
                EXPECT_EQ(test.expected, matches[0].local);
                EXPECT_EQ(test.expected, matches[0].global);
            }
        }
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->PrefixMatchWithSwaByHost(
                      request_context_.get(), keys, test.window_size, false, {"disk"}, groups, matches));
        EXPECT_TRUE(matches.empty());
    }
}

TEST_F(MetaSearcherTest, TestSwaIgnoresOtherGroupsAndPreservesFullAndStateRequirements) {
    const MetaSearcher::KeyVector keys = {120300, 120301, 120302, 120303, 120304, 120305};
    const std::string host = "swa-extra-groups:80";
    const std::vector<std::vector<std::string>> specs_by_key = {
        {"fa", "fb", "wa"},                     // Complete F/W, no auxiliary specs.
        {"fa", "fb", "wa"},                     // Complete F/W, no auxiliary specs.
        {"fa", "fb", "draft", "draft_swa"},     // Auxiliary specs cannot replace W.
        {"fa", "fb", "wa"},                     // Window restarts here (len 1).
        {"fa", "fb", "wa", "draft", "indexer"}, // Complete 2-block window (keys[3..4]).
        {"fa", "wa", "draft", "draft_swa"},     // Auxiliary specs cannot replace missing F spec fb.
    };
    CacheLocationMapVector locations(keys.size());
    const std::string id = "kvs#event_report_l1p5#mem#" + host;
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<LocationSpec> specs;
        for (const auto &name : specs_by_key[i]) {
            specs.emplace_back(name, "event_report://" + host + "/mem");
        }
        locations[i][id] = std::make_shared<CacheLocation>(
            id, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, specs.size(), specs);
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, locations, properties).ec);

    const std::vector<LocationSpecGroup> fw_groups = {
        LocationSpecGroup("Full", {"fa", "fb"}),
        LocationSpecGroup("WindowSWA", {"wa"}),
    };
    struct Case {
        MetaSearcher::KeyVector keys;
        size_t window_blocks;
        bool eagle;
        int64_t expected;
    };
    const std::vector<Case> cases = {
        {keys, 2, false, 5},
        {keys, 2, true, 2},
        {keys, 3, false, 2},
        {{keys[5]}, 1, false, 0},
    };
    for (size_t extra_groups : {0u, 1u, 2u, 3u}) {
        SCOPED_TRACE(extra_groups);
        auto groups = fw_groups;
        if (extra_groups >= 1) {
            groups.emplace_back("Draft", std::vector<std::string>{"draft"});
        }
        if (extra_groups >= 2) {
            groups.emplace_back("DraftSWA", std::vector<std::string>{"draft_swa"});
        }
        if (extra_groups >= 3) {
            groups.emplace_back("Indexer", std::vector<std::string>{"indexer"});
            groups.emplace_back("Linear", std::vector<std::string>{"la"});
        }
        for (const auto &test : cases) {
            SCOPED_TRACE(test.keys.size());
            SCOPED_TRACE(test.window_blocks);
            SCOPED_TRACE(test.eagle);
            for (size_t top_k : {0u, 1u}) {
                SCOPED_TRACE(top_k);
                std::vector<MetaSearcher::HostCacheMatch> matches;
                ASSERT_EQ(
                    EC_OK,
                    meta_searcher_->PrefixMatchWithSwaByHost(request_context_.get(),
                                                             test.keys,
                                                             test.window_blocks,
                                                             test.eagle,
                                                             {"mem"},
                                                             groups,
                                                             matches,
                                                             nullptr,
                                                             top_k,
                                                             {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}));
                if (test.expected == 0) {
                    EXPECT_TRUE(matches.empty());
                } else {
                    ASSERT_EQ(1u, matches.size());
                    EXPECT_EQ(host, matches[0].host_ip_port);
                    EXPECT_EQ(test.expected, matches[0].local);
                    EXPECT_EQ(test.expected, matches[0].global);
                }
            }
        }
    }
}

TEST_F(MetaSearcherTest, TestSwaRejectsMissingRequiredGroups) {
    const std::vector<std::vector<LocationSpecGroup>> invalid_groups = {
        {},
        {LocationSpecGroup("F0", {"f"})},
        {LocationSpecGroup("W0", {"w"})},
        {LocationSpecGroup("F0", {"f"}), LocationSpecGroup("L0", {"w"})},
        {LocationSpecGroup("F0", {"f"}), LocationSpecGroup("Draft", {"d"}), LocationSpecGroup("DraftSWA", {"ds"})},
    };
    for (const auto &groups : invalid_groups) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        EXPECT_EQ(EC_BADARGS,
                  meta_searcher_->PrefixMatchWithSwaByHost(request_context_.get(), {1}, 3, false, {}, groups, matches));
    }
}

TEST_F(MetaSearcherTest, TestAuxiliaryOnlyHostDoesNotConsumeTopKSlot) {
    const MetaSearcher::KeyVector keys = {120400};
    const std::string host_a = "10.0.0.1:8080"; // Lexicographically precedes host_b.
    const std::string host_b = "10.0.0.2:8080";
    const auto make_loc =
        [](const std::string &id, DataStorageType type, const std::string &uri, const std::vector<std::string> &names) {
            std::vector<LocationSpec> specs;
            for (const auto &name : names) {
                specs.emplace_back(name, uri);
            }
            return std::make_shared<CacheLocation>(id, CLS_SERVING, type, specs.size(), specs);
        };

    // SWA: A holds only auxiliary Draft, B holds Full, Tair holds Window.
    // With top_k_host_count=1, A must not crowd out B.
    {
        CacheLocationMapVector locations(1);
        locations[0]["kvs#event_report_l1p5#mem#" + host_a] =
            make_loc("kvs#event_report_l1p5#mem#" + host_a,
                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                     "event_report://" + host_a + "/mem",
                     {"draft"});
        locations[0]["kvs#event_report_l1p5#mem#" + host_b] =
            make_loc("kvs#event_report_l1p5#mem#" + host_b,
                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                     "event_report://" + host_b + "/mem",
                     {"full"});
        locations[0]["tair#swa"] =
            make_loc("tair#swa", DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "pace://pool/swa", {"swa"});
        PropertyMapVector properties;
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, locations, properties).ec);

        const std::vector<LocationSpecGroup> groups = {
            LocationSpecGroup("Full", {"full"}),
            LocationSpecGroup("WindowSWA", {"swa"}),
            LocationSpecGroup("Draft", {"draft"}),
        };
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->PrefixMatchWithSwaByHost(request_context_.get(),
                                                           keys,
                                                           1,
                                                           false,
                                                           {"mem"},
                                                           groups,
                                                           matches,
                                                           nullptr,
                                                           1,
                                                           {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL},
                                                           &policy_));
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(host_b, matches[0].host_ip_port);
        EXPECT_EQ(0, matches[0].local);
        EXPECT_EQ(1, matches[0].global);
    }

    // Mamba: A holds only ignored W, B holds Full, Tair holds Linear.
    {
        const MetaSearcher::KeyVector mamba_keys = {120401};
        CacheLocationMapVector locations(1);
        locations[0]["kvs#event_report_l1p5#mem#" + host_a] =
            make_loc("kvs#event_report_l1p5#mem#" + host_a,
                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                     "event_report://" + host_a + "/mem",
                     {"swa"});
        locations[0]["kvs#event_report_l1p5#mem#" + host_b] =
            make_loc("kvs#event_report_l1p5#mem#" + host_b,
                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                     "event_report://" + host_b + "/mem",
                     {"full"});
        locations[0]["tair#linear"] =
            make_loc("tair#linear", DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "pace://pool/linear", {"linear"});
        PropertyMapVector properties;
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), mamba_keys, locations, properties).ec);

        const std::vector<LocationSpecGroup> groups = {
            LocationSpecGroup("Full", {"full"}),
            LocationSpecGroup("Linear", {"linear"}),
            LocationSpecGroup("WindowSWA", {"swa"}),
        };
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                             mamba_keys,
                                                             false,
                                                             {"mem"},
                                                             groups,
                                                             matches,
                                                             nullptr,
                                                             1,
                                                             {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL},
                                                             &policy_));
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(host_b, matches[0].host_ip_port);
        EXPECT_EQ(0, matches[0].local);
        EXPECT_EQ(1, matches[0].global);
    }
}

TEST_F(MetaSearcherTest, TestMambaProgressiveBitsetMatchesReferenceAcrossParallelReadChunks) {
    constexpr size_t kKeyCount = 40000;
    constexpr size_t kFullPrefix = 37001;
    constexpr size_t kLastStateBeforeEaglePop = 36960;
    const std::set<size_t> state_indices = {0, 63, 64, 4095, 4096, 20479, 20480, kLastStateBeforeEaglePop, 37000};
    const std::string host = "parallel-mamba-host:8080";
    const std::string location_id = "kvs#event_report_l1p5#mem#" + host;

    // The fixture's normal capacity is intentionally small. Recreate only
    // this test's pure-local index with enough entries to cross the 4096-key
    // probe and multiple 16384-key parallel read ranges.
    meta_searcher_.reset();
    meta_indexer_.reset();
    meta_indexer_ = CreateMetaIndexer(kKeyCount + 16);
    ASSERT_TRUE(meta_indexer_);
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 8));
    meta_searcher_ = std::make_shared<MetaSearcher>(meta_indexer_, dummy_check_loc_data_exist, dummy_submit_del_req);

    auto make_location = [&](bool has_full, bool has_state) {
        std::vector<LocationSpec> specs;
        if (has_full) {
            specs.emplace_back("full_0", "event_report://" + host + "/mem");
        }
        if (has_state) {
            specs.emplace_back("state_0", "event_report://" + host + "/mem");
        }
        return std::make_shared<CacheLocation>(location_id,
                                               CacheLocationStatus::CLS_SERVING,
                                               DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                               specs.size(),
                                               std::move(specs));
    };
    const auto full_only = make_location(true, false);
    const auto full_and_state = make_location(true, true);
    const auto state_only = make_location(false, true);
    const auto other_only = std::make_shared<CacheLocation>(
        location_id,
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
        1,
        std::vector<LocationSpec>{LocationSpec("other", "event_report://" + host + "/mem")});

    MetaSearcher::KeyVector keys(kKeyCount);
    std::iota(keys.begin(), keys.end(), 20000);
    CacheLocationMapVector location_maps(kKeyCount);
    for (size_t key_index = 0; key_index < kKeyCount; ++key_index) {
        const bool has_full = key_index < kFullPrefix;
        const bool has_state = state_indices.find(key_index) != state_indices.end();
        CacheLocationConstPtr location;
        if (has_full && has_state) {
            location = full_and_state;
        } else if (has_full) {
            location = full_only;
        } else if (has_state) {
            location = state_only;
        } else {
            // Keep the reporter present beyond the full prefix without
            // accidentally satisfying either required group.
            location = other_only;
        }
        location_maps[key_index].emplace(location_id, std::move(location));
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, location_maps, properties).ec);

    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full_0"}),
        LocationSpecGroup("L0", {"state_0"}),
    };
    auto run = [&](bool use_eagle_pop, size_t top_k_host_count) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        EXPECT_EQ(EC_OK,
                  meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                             keys,
                                                             use_eagle_pop,
                                                             {"mem"},
                                                             groups,
                                                             matches,
                                                             nullptr,
                                                             top_k_host_count,
                                                             {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                              DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                             &policy_));
        EXPECT_EQ(1u, matches.size());
        return matches.empty() ? int64_t{-1} : matches.front().local;
    };

    // top_k_host_count=1 intentionally selects the established full-materialize
    // implementation as a semantic reference for the progressive bitset path.
    EXPECT_EQ(static_cast<int64_t>(kFullPrefix), run(false, 0));
    EXPECT_EQ(run(false, 1), run(false, 0));
    EXPECT_EQ(static_cast<int64_t>(kLastStateBeforeEaglePop + 1), run(true, 0));
    EXPECT_EQ(run(true, 1), run(true, 0));
    const std::vector<LocationSpecGroup> swa_groups = {
        LocationSpecGroup("F0", {"full_0"}),
        LocationSpecGroup("W0", {"state_0"}),
    };
    for (bool eagle : {false, true}) {
        for (size_t top_k : {0u, 1u}) {
            std::vector<MetaSearcher::HostCacheMatch> matches;
            ASSERT_EQ(EC_OK,
                      meta_searcher_->PrefixMatchWithSwaByHost(request_context_.get(),
                                                               keys,
                                                               2,
                                                               eagle,
                                                               {"mem"},
                                                               swa_groups,
                                                               matches,
                                                               nullptr,
                                                               top_k,
                                                               {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}));
            ASSERT_EQ(1u, matches.size());
            // The last adjacent states are at zero-based 20479/20480.
            EXPECT_EQ(20481, matches[0].local);
            EXPECT_EQ(20481, matches[0].global);
        }
    }
}

class SnapshotPersistentBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Get(RequestContext *context,
                               const KeyVector &keys,
                               CacheLocationMapVector &locations,
                               PropertyMapVector &properties) noexcept override {
        std::vector<ErrorCode> errors = MetaLocalBackend::Get(context, keys, locations, properties);
        // Redis does not synthesize Local's access-time property during Get.
        for (PropertyMap &property : properties) {
            property.erase(PROPERTY_LRU_TIME);
        }
        return errors;
    }
};

class PartialSnapshotUpsertBackend : public SnapshotPersistentBackend {
public:
    KeyType failed_key = 2;

    std::vector<ErrorCode> Upsert(RequestContext *context,
                                  const KeyVector &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        std::vector<ErrorCode> errors = MetaLocalBackend::Upsert(context, keys, locations, properties);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == failed_key) {
                errors[i] = EC_IO_ERROR;
            }
        }
        return errors;
    }
};

class SnapshotWriteTest : public MetaSearcherTest {
public:
    void SetUp() override { request_context_ = std::make_shared<RequestContext>("snapshot"); }

    void Init(int mode) {
        meta_searcher_.reset();
        meta_indexer_.reset();
        const std::string instance_id = "snapshot_" + std::to_string(mode);
        auto info = std::make_shared<InstanceInfo>("",
                                                   "group",
                                                   instance_id,
                                                   1024,
                                                   std::vector<LocationSpecInfo>{LocationSpecInfo("tp0", 4096)},
                                                   ModelDeployment{},
                                                   std::vector<LocationSpecGroup>{},
                                                   0);
        auto config = std::make_shared<MetaIndexerConfig>();
        config->SetMaxKeyCount(3);
        config->SetMutexShardNum(2);
        config->SetBatchKeySize(2);
        meta_indexer_ = std::make_shared<MetaIndexer>(info);
        ASSERT_EQ(EC_OK, meta_indexer_->Init(instance_id, config));
        if (mode != 0) {
            MetaStorageBackendManager &manager = *meta_indexer_->backend_manager_;
            ASSERT_EQ(EC_OK, manager.persistent_backend_->Close());
            auto backend_config = std::make_shared<MetaStorageBackendConfig>();
            backend_config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
            manager.persistent_backend_ = std::make_unique<SnapshotPersistentBackend>();
            manager.cache_backend_ = std::make_unique<MetaLocalBackend>();
            ASSERT_EQ(EC_OK, manager.persistent_backend_->Init(instance_id, backend_config));
            ASSERT_EQ(EC_OK, manager.cache_backend_->Init(instance_id, backend_config));
            ASSERT_EQ(EC_OK, manager.persistent_backend_->Open());
            ASSERT_EQ(EC_OK, manager.cache_backend_->Open());
            manager.recover_state_.store(mode == 2 ? MetaStorageBackendManager::RecoverState::kRecover
                                                   : MetaStorageBackendManager::RecoverState::kRunning);
        }
        meta_searcher_ =
            std::make_shared<MetaSearcher>(meta_indexer_, dummy_check_loc_data_exist, dummy_submit_del_req);
    }

    std::string Id(int reporter) { return "kvs#event_report_l2#mem#127.0.0.1:" + std::to_string(reporter); }

    MetaSearcher::ReplaceLocationSpecsTask Task(int reporter, uint64_t size) {
        return {Id(reporter),
                DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                CLS_SERVING,
                {LocationSpec("tp0",
                              "event_report://127.0.0.1:" + std::to_string(reporter) +
                                  "/mem?s_v=11111111&size=" + std::to_string(size))}};
    }

    void Seed() {
        const auto seed = [this](const std::vector<ErrorCode> &,
                                 const LocationIdVector &ids,
                                 size_t key_index,
                                 CacheLocationVector &locations,
                                 PropertyMap &) {
            locations.clear();
            for (const std::string &id : ids) {
                const int reporter = id == Id(1) ? 1 : 2;
                const MetaSearcher::ReplaceLocationSpecsTask task =
                    Task(reporter, key_index == 0 ? (reporter == 1 ? 7 : 11) : 5);
                auto location = std::make_shared<CacheLocation>(id, CLS_SERVING, task.type, 1, task.specs);
                location->set_create_time(key_index == 0 ? (reporter == 1 ? 123 : 456) : 789);
                locations.push_back(std::move(location));
            }
            return LocationModifierResult{MA_OK, std::vector<ErrorCode>(ids.size(), EC_OK)};
        };
        ASSERT_EQ(EC_OK,
                  meta_indexer_
                      ->ReadModifyWriteTargetLocations(request_context_.get(), {1, 2}, {{Id(1), Id(2)}, {Id(2)}}, seed)
                      .ec);
        EXPECT_EQ(0u, meta_indexer_->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, 23));
    }

    CacheLocationMap Read(KeyType key) {
        CacheLocationMapVector locations;
        const MetaIndexer::Result result = meta_indexer_->GetLocations(request_context_.get(), {key}, locations);
        EXPECT_EQ(EC_OK, result.ec);
        EXPECT_EQ(1u, locations.size());
        return locations.empty() ? CacheLocationMap{} : locations.front();
    }
};

TEST_F(SnapshotWriteTest, PreservesCountsTimesPeersAndCapacityAcrossLocalCachedAndRecovery) {
    for (const int mode : {0, 1, 2}) {
        SCOPED_TRACE(mode);
        ASSERT_NO_FATAL_FAILURE(Init(mode));
        ASSERT_NO_FATAL_FAILURE(Seed());
        if (mode == 2) {
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
                      meta_indexer_->backend_manager_->cache_backend_->Delete(nullptr, {1, 2}));
        }
        const int64_t started = TimestampUtil::GetCurrentTimeUs();
        std::vector<ErrorCode> errors;
        for (size_t round = 0; round < 2; ++round) {
            std::vector<MetaSearcher::ReplaceLocationSpecsTask> tasks{
                Task(1, 17), Task(3, 19), Task(1, 23), Task(1, 29)};
            const ErrorCode ec = meta_searcher_->BatchReplaceLocationSpecsFlat(
                request_context_.get(), {1, 2, 3, 4}, {0, 2, 3, 4, 4}, tasks, errors, nullptr);
            EXPECT_EQ(EC_OK, ec);
            ASSERT_EQ((std::vector<ErrorCode>(4, EC_OK)), errors);
            EXPECT_EQ(3u, meta_indexer_->GetKeyCount());
            EXPECT_EQ(6u, meta_indexer_->GetLocationCount());
            EXPECT_EQ(104u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
        }
        const CacheLocationMap first = Read(1);
        const CacheLocationMap second = Read(2);
        const CacheLocationMap third = Read(3);
        ASSERT_EQ(3u, first.size());
        ASSERT_EQ(2u, second.size());
        ASSERT_EQ(1u, third.size());
        EXPECT_EQ(123, first.at(Id(1))->create_time());
        EXPECT_EQ(456, first.at(Id(2))->create_time());
        EXPECT_EQ(789, second.at(Id(2))->create_time());
        EXPECT_GE(first.at(Id(3))->create_time(), started);
        EXPECT_GE(second.at(Id(1))->create_time(), started);
        EXPECT_GE(third.at(Id(1))->create_time(), started);

        std::vector<MetaSearcher::ReplaceLocationSpecsTask> tasks{Task(1, 31), Task(1, 37)};
        EXPECT_NE(EC_OK,
                  meta_searcher_->BatchReplaceLocationSpecsFlat(
                      request_context_.get(), {1, 5}, {0, 1, 2}, tasks, errors, nullptr));
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}), errors);
        EXPECT_EQ(3u, meta_indexer_->GetKeyCount());
        EXPECT_EQ(6u, meta_indexer_->GetLocationCount());
        EXPECT_EQ(118u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
        EXPECT_EQ(123, Read(1).at(Id(1))->create_time());
        tasks = {Task(1, 99)};
        const MetaSearcher::AcquireMetadataWriteLeaseFunc deny = [] {
            return std::pair<ErrorCode, MetaSearcher::MetadataWriteLease>{EC_MISMATCH, {}};
        };
        EXPECT_NE(
            EC_OK,
            meta_searcher_->BatchReplaceLocationSpecsFlat(request_context_.get(), {1}, {0, 1}, tasks, errors, deny));
        EXPECT_EQ((std::vector<ErrorCode>{EC_MISMATCH}), errors);
        EXPECT_EQ(3u, meta_indexer_->GetKeyCount());
        EXPECT_EQ(6u, meta_indexer_->GetLocationCount());
        EXPECT_EQ(118u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
        EXPECT_EQ(Task(1, 31).specs.front().uri(), Read(1).at(Id(1))->SpecUriString(0));
        if (mode != 0) {
            CacheLocationMapVector persistent;
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
                      meta_indexer_->backend_manager_->persistent_backend_->GetLocations(nullptr, {1}, persistent));
            ASSERT_EQ(3u, persistent.front().size());
            EXPECT_EQ(456, persistent.front().at(Id(2))->create_time());
        }
    }
}

TEST_F(SnapshotWriteTest, CountsOnlyReportedSuccessesAndRetryWithoutDuplicatingCounts) {
    ASSERT_NO_FATAL_FAILURE(Init(1));
    MetaStorageBackendManager &manager = *meta_indexer_->backend_manager_;
    ASSERT_EQ(EC_OK, manager.persistent_backend_->Close());
    auto backend = std::make_unique<PartialSnapshotUpsertBackend>();
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
    ASSERT_EQ(EC_OK, backend->Init("partial_snapshot", config));
    ASSERT_EQ(EC_OK, backend->Open());
    manager.persistent_backend_ = std::move(backend);
    std::vector<ErrorCode> errors;
    std::vector<MetaSearcher::ReplaceLocationSpecsTask> tasks{Task(1, 7), Task(1, 11), Task(1, 13)};
    EXPECT_NE(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecsFlat(
                  request_context_.get(), {1, 2, 3}, {0, 1, 2, 3}, tasks, errors, nullptr));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_IO_ERROR, EC_OK}), errors);
    EXPECT_EQ(2u, meta_indexer_->GetKeyCount());
    EXPECT_EQ(2u, meta_indexer_->GetLocationCount());
    EXPECT_EQ(20u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
    const int64_t original_time = Read(1).at(Id(1))->create_time();
    static_cast<PartialSnapshotUpsertBackend &>(*manager.persistent_backend_).failed_key = -1;
    for (size_t attempt = 0; attempt < 2; ++attempt) {
        tasks = {Task(1, 7), Task(1, 11), Task(1, 13)};
        ASSERT_EQ(EC_OK,
                  meta_searcher_->BatchReplaceLocationSpecsFlat(
                      request_context_.get(), {1, 2, 3}, {0, 1, 2, 3}, tasks, errors, nullptr));
        EXPECT_EQ((std::vector<ErrorCode>(3, EC_OK)), errors);
        EXPECT_EQ(3u, meta_indexer_->GetKeyCount());
        EXPECT_EQ(3u, meta_indexer_->GetLocationCount());
        EXPECT_EQ(31u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
        EXPECT_EQ(original_time, Read(1).at(Id(1))->create_time());
    }
}

TEST_F(MetaSearcherTest, TestHostQueryCallbacksMatchUnfilteredResults) {
    const std::string instance_id = "host_query_callbacks";
    auto info = std::make_shared<InstanceInfo>("",
                                               "group",
                                               instance_id,
                                               1024,
                                               std::vector<LocationSpecInfo>{LocationSpecInfo("tp0", 4096)},
                                               ModelDeployment{},
                                               std::vector<LocationSpecGroup>{},
                                               0);
    auto config = std::make_shared<MetaIndexerConfig>();
    config->SetMaxKeyCount(100);
    config->SetMutexShardNum(8);
    config->SetBatchKeySize(2);
    meta_searcher_.reset();
    meta_indexer_ = std::make_shared<MetaIndexer>(info);
    ASSERT_EQ(EC_OK, meta_indexer_->Init(instance_id, config));
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(4, 1, 2, 8));
    meta_searcher_ = std::make_shared<MetaSearcher>(meta_indexer_, dummy_check_loc_data_exist, dummy_submit_del_req);
    const MetaSearcher::KeyVector keys{1, 2, 3, 4};
    const std::string first_id = "kvs#event_report_l1p5#mem#127.0.0.1:1";
    const std::string second_id = "kvs#event_report_l2#mem#127.0.0.1:2";
    const LocationIdsPerKey ids{{first_id, second_id}, {first_id, second_id}, {second_id}, {second_id}};
    const auto upsert = [](const std::vector<ErrorCode> &,
                           const LocationIdVector &location_ids,
                           size_t key_index,
                           CacheLocationVector &locations,
                           PropertyMap &) {
        locations.clear();
        for (const std::string &id : location_ids) {
            const bool l1p5 = id.find("event_report_l1p5") != std::string::npos;
            const std::string host = l1p5 ? "127.0.0.1:1" : "127.0.0.1:2";
            locations.push_back(std::make_shared<CacheLocation>(
                id,
                CLS_SERVING,
                l1p5 ? DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5
                     : DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                1,
                std::vector<LocationSpec>{LocationSpec(
                    "tp0", "event_report://" + host + "/mem?s_v=11111111&size=7&key=" + std::to_string(key_index))}));
        }
        return LocationModifierResult{MA_OK, std::vector<ErrorCode>(location_ids.size(), EC_OK)};
    };
    ASSERT_EQ(EC_OK, meta_indexer_->ReadModifyWriteTargetLocations(request_context_.get(), keys, ids, upsert).ec);
    const MetaSearcher::KeyVector query{1, 2, 3, 4, 999};
    MetaSearcher::HostCacheQueryCallbacks callbacks;
    callbacks.check_event_report_location = [](const CacheLocation &location,
                                               MetaSearcher::HostCacheLocationInfo &out) {
        EXPECT_TRUE(IsEventReportStorageType(location.type()));
        out = {};
        return true;
    };
    const std::vector<DataStorageType> backends{DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL};
    for (const size_t top_k : {0u, 1u, 2u}) {
        for (const int query_type : {0, 1, 2}) {
            const auto run = [&](const MetaSearcher::HostCacheQueryCallbacks *check) {
                std::vector<MetaSearcher::HostCacheMatch> matches;
                ErrorCode ec;
                if (query_type == 0) {
                    ec = meta_searcher_->PrefixMatchByHost(
                        request_context_.get(), query, false, {"mem"}, matches, check, top_k, backends, &policy_);
                } else if (query_type == 1) {
                    ec = meta_searcher_->PrefixMatchWithMambaByHost(
                        request_context_.get(),
                        query,
                        false,
                        {"mem"},
                        {LocationSpecGroup("F0", {"tp0"}), LocationSpecGroup("L0", {"tp0"})},
                        matches,
                        check,
                        top_k,
                        backends,
                        &policy_);
                } else {
                    ec = meta_searcher_->PrefixMatchWithSwaByHost(
                        request_context_.get(),
                        query,
                        2,
                        false,
                        {"mem"},
                        {LocationSpecGroup("F0", {"tp0"}), LocationSpecGroup("W0", {"tp0"})},
                        matches,
                        check,
                        top_k,
                        backends,
                        &policy_);
                }
                EXPECT_EQ(EC_OK, ec);
                std::sort(matches.begin(),
                          matches.end(),
                          [](const MetaSearcher::HostCacheMatch &a, const MetaSearcher::HostCacheMatch &b) {
                              return a.host_ip_port < b.host_ip_port;
                          });
                return matches;
            };
            const std::vector<MetaSearcher::HostCacheMatch> expected = run(nullptr);
            const std::vector<MetaSearcher::HostCacheMatch> actual = run(&callbacks);
            ASSERT_EQ(2u, expected.size());
            ASSERT_EQ(expected.size(), actual.size());
            for (size_t i = 0; i < expected.size(); ++i) {
                EXPECT_EQ(expected[i].host_ip_port, actual[i].host_ip_port);
                EXPECT_EQ(expected[i].local, actual[i].local);
                EXPECT_EQ(expected[i].global, actual[i].global);
            }
        }
    }
}

TEST_F(MetaSearcherTest, TestProgressiveHostPrefixesMatchRandomizedFullReadReference) {
    constexpr size_t kKeyCount = 6000;
    constexpr size_t kHostCount = 6;
    constexpr size_t kLongMambaFullPrefix = 5501;

    meta_searcher_.reset();
    meta_indexer_.reset();
    meta_indexer_ = CreateMetaIndexer(kKeyCount + 16);
    ASSERT_TRUE(meta_indexer_);
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 8));
    meta_searcher_ = std::make_shared<MetaSearcher>(meta_indexer_, dummy_check_loc_data_exist, dummy_submit_del_req);

    std::vector<std::string> hosts;
    hosts.reserve(kHostCount);
    for (size_t host_index = 0; host_index < kHostCount; ++host_index) {
        hosts.push_back("random-reference-host-" + std::to_string(host_index) + ":8080");
    }

    MetaSearcher::KeyVector keys(kKeyCount);
    std::iota(keys.begin(), keys.end(), 300000);
    CacheLocationMapVector location_maps(kKeyCount);
    std::mt19937 random(0x51A7E5u);
    auto add_location = [&](size_t key_index,
                            size_t host_index,
                            std::string_view medium,
                            DataStorageType type,
                            CacheLocationStatus status,
                            std::vector<std::string> spec_names,
                            bool valid_uri) {
        const std::string type_name =
            type == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2 ? "event_report_l2" : "event_report_l1p5";
        const std::string location_id = "kvs#" + type_name + "#" + std::string(medium) + "#" + hosts[host_index];
        std::vector<LocationSpec> specs;
        specs.reserve(spec_names.size());
        for (auto &name : spec_names) {
            specs.emplace_back(std::move(name),
                               valid_uri ? "event_report://" + hosts[host_index] + "/" + std::string(medium)
                                         : "missing-uri-scheme");
        }
        location_maps[key_index].emplace(
            location_id, std::make_shared<CacheLocation>(location_id, status, type, specs.size(), std::move(specs)));
    };

    for (size_t key_index = 0; key_index < kKeyCount; ++key_index) {
        // Host zero guarantees that both algorithms must cross the synchronous
        // 4096-key probe. Its ordinary prefix spans the request, while its
        // Mamba full prefix stops inside the parallel suffix.
        std::vector<std::string> primary_specs = key_index < kLongMambaFullPrefix
                                                     ? std::vector<std::string>{"full_a", "full_b"}
                                                     : std::vector<std::string>{"other"};
        if (key_index == 0 || key_index % 97 == 0 || key_index == 4095 || key_index == 4096 ||
            key_index == kLongMambaFullPrefix - 1) {
            primary_specs.push_back("state_a");
            primary_specs.push_back("state_b");
        }
        add_location(key_index,
                     0,
                     "mem",
                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                     CacheLocationStatus::CLS_SERVING,
                     std::move(primary_specs),
                     true);
        if (key_index % 3 != 1) {
            add_location(key_index,
                         0,
                         "ssd",
                         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                         CacheLocationStatus::CLS_SERVING,
                         {"ssd_aux"},
                         true);
        }

        for (size_t host_index = 1; host_index < kHostCount; ++host_index) {
            const uint32_t sample = random();
            if (key_index != 0 && sample % 5 == 0) {
                continue;
            }
            const auto status = key_index == 0 || sample % 7 > 2 ? CacheLocationStatus::CLS_SERVING
                                                                 : static_cast<CacheLocationStatus>(sample % 3 + 1);
            std::vector<std::string> names;
            if (key_index == 0 || (sample & 1U) != 0) {
                names.push_back("full_a");
            }
            if (key_index == 0 || (sample & 2U) != 0) {
                names.push_back("full_b");
            }
            if (key_index == 0 || sample % 11 == 0) {
                names.push_back("state_a");
                names.push_back("state_b");
            }
            if (names.empty()) {
                names.push_back("other");
            }
            add_location(key_index,
                         host_index,
                         sample % 2 == 0 ? "mem" : "ssd",
                         sample % 3 == 0 ? DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2
                                         : DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                         status,
                         std::move(names),
                         key_index == 0 || sample % 13 != 0);
        }
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, location_maps, properties).ec);

    auto positive_local_prefixes = [](const std::vector<MetaSearcher::HostCacheMatch> &matches) {
        std::map<std::string, int64_t> prefixes;
        for (const auto &match : matches) {
            if (match.local > 0) {
                prefixes.emplace(match.host_ip_port, match.local);
            } else {
                // Remote evaluation may also return hosts recovered from a zero local prefix.
                EXPECT_GT(match.global, 0);
            }
        }
        return prefixes;
    };
    const std::vector<std::vector<std::string>> medium_filters = {{}, {"mem"}, {"ssd"}};
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full_a", "full_b"}),
        LocationSpecGroup("L0", {"state_a", "state_b"}),
    };
    for (const auto &medium_filter : medium_filters) {
        for (const bool use_eagle_pop : {false, true}) {
            std::vector<MetaSearcher::HostCacheMatch> progressive;
            std::vector<MetaSearcher::HostCacheMatch> full_read;
            ASSERT_EQ(EC_OK,
                      meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                        keys,
                                                        use_eagle_pop,
                                                        medium_filter,
                                                        progressive,
                                                        nullptr,
                                                        0,
                                                        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                        &policy_));
            ASSERT_EQ(EC_OK,
                      meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                        keys,
                                                        use_eagle_pop,
                                                        medium_filter,
                                                        full_read,
                                                        nullptr,
                                                        kHostCount,
                                                        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                        &policy_));
            EXPECT_EQ(positive_local_prefixes(full_read), positive_local_prefixes(progressive));

            ASSERT_EQ(EC_OK,
                      meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                                 keys,
                                                                 use_eagle_pop,
                                                                 medium_filter,
                                                                 groups,
                                                                 progressive,
                                                                 nullptr,
                                                                 0,
                                                                 {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                                 &policy_));
            ASSERT_EQ(EC_OK,
                      meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                                 keys,
                                                                 use_eagle_pop,
                                                                 medium_filter,
                                                                 groups,
                                                                 full_read,
                                                                 nullptr,
                                                                 kHostCount,
                                                                 {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                                 &policy_));
            EXPECT_EQ(positive_local_prefixes(full_read), positive_local_prefixes(progressive));
        }
    }
}

TEST_F(MetaSearcherTest, TestPrefixMatchByHostExcludesEveryNonServingStatusWithAndWithoutP2P) {
    const MetaSearcher::KeyVector keys = {10040, 10041};
    const std::vector<std::pair<std::string, CacheLocationStatus>> hosts = {
        {"serving-host:8080", CacheLocationStatus::CLS_SERVING},
        {"new-host:8080", CacheLocationStatus::CLS_NEW},
        {"writing-host:8080", CacheLocationStatus::CLS_WRITING},
        {"deleting-host:8080", CacheLocationStatus::CLS_DELETING},
        {"not-found-host:8080", CacheLocationStatus::CLS_NOT_FOUND},
    };
    CacheLocationMapVector location_maps(keys.size());
    for (auto &location_map : location_maps) {
        for (const auto &[host, status] : hosts) {
            const std::string location_id = "kvs#event_report_l1p5#mem#" + host;
            location_map.emplace(
                location_id,
                std::make_shared<CacheLocation>(
                    location_id,
                    status,
                    DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                    2,
                    std::vector<LocationSpec>{LocationSpec("full_0", "event_report://" + host + "/mem"),
                                              LocationSpec("state_0", "event_report://" + host + "/mem")}));
        }
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, location_maps, properties).ec);

    auto verify_prefix = [&](size_t top_k_host_count) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                    keys,
                                                    false,
                                                    {"mem"},
                                                    matches,
                                                    nullptr,
                                                    top_k_host_count,
                                                    {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                    &policy_));
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ("serving-host:8080", matches[0].host_ip_port);
        EXPECT_EQ(2, matches[0].local);
        EXPECT_EQ(2, matches[0].global);
    };
    verify_prefix(0);
    verify_prefix(5);

    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full_0"}),
        LocationSpecGroup("L0", {"state_0"}),
    };
    auto verify_mamba = [&](size_t top_k_host_count) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                             keys,
                                                             false,
                                                             {"mem"},
                                                             groups,
                                                             matches,
                                                             nullptr,
                                                             top_k_host_count,
                                                             {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                              DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                             &policy_));
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ("serving-host:8080", matches[0].host_ip_port);
        EXPECT_EQ(2, matches[0].local);
        EXPECT_EQ(2, matches[0].global);
    };
    verify_mamba(0);
    verify_mamba(5);
    for (size_t top_k : {0u, 5u}) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->PrefixMatchWithSwaByHost(
                      request_context_.get(),
                      keys,
                      3,
                      false,
                      {"mem"},
                      {LocationSpecGroup("F0", {"full_0"}), LocationSpecGroup("W0", {"state_0"})},
                      matches,
                      nullptr,
                      top_k,
                      {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2}));
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ("serving-host:8080", matches[0].host_ip_port);
        EXPECT_EQ(2, matches[0].local);
        EXPECT_EQ(2, matches[0].global);
    }
}

TEST_F(MetaSearcherTest, TestHostPrefixQueriesPropagateMetadataErrorsWithAndWithoutP2P) {
    auto *backend = ReplaceWithPrefixReadBackend();
    ASSERT_TRUE(backend);
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 1, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 1));

    const MetaSearcher::KeyVector keys = {10100, 10101, 10102};
    const std::string host = "error-host:8080";
    const std::string location_id = "kvs#event_report_l1p5#mem#" + host;
    CacheLocationMapVector location_maps(keys.size());
    for (auto &location_map : location_maps) {
        location_map.emplace(
            location_id,
            std::make_shared<CacheLocation>(
                location_id,
                CacheLocationStatus::CLS_SERVING,
                DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                2,
                std::vector<LocationSpec>{LocationSpec("full_0", "event_report://" + host + "/mem"),
                                          LocationSpec("state_0", "event_report://" + host + "/mem")}));
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, location_maps, properties).ec);
    backend->SetFailedKey(keys[1]);

    for (size_t top_k_host_count : {size_t{0}, size_t{1}}) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        EXPECT_EQ(EC_TIMEOUT,
                  meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                    keys,
                                                    false,
                                                    {"mem"},
                                                    matches,
                                                    nullptr,
                                                    top_k_host_count,
                                                    {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                    &policy_));
        EXPECT_TRUE(matches.empty());
    }

    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full_0"}),
        LocationSpecGroup("L0", {"state_0"}),
    };
    for (size_t top_k_host_count : {size_t{0}, size_t{1}}) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        EXPECT_EQ(EC_TIMEOUT,
                  meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                             keys,
                                                             false,
                                                             {"mem"},
                                                             groups,
                                                             matches,
                                                             nullptr,
                                                             top_k_host_count,
                                                             {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                              DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2},
                                                             &policy_));
        EXPECT_TRUE(matches.empty());
    }
}

TEST_F(MetaSearcherTest, TestProgressiveHostPrefixOrdersParallelErrorsAndVisitorCancellation) {
    constexpr size_t kKeyCount = 40000;
    constexpr size_t kFailureIndex = 20000;
    constexpr size_t kHostStopIndex = 97;
    constexpr size_t kProbeKeyCount = 4096;
    const std::string host = "progressive-error-host:8080";
    const std::string other_host = "progressive-other-host:8080";

    meta_searcher_.reset();
    meta_indexer_.reset();
    meta_indexer_ = CreateMetaIndexer(kKeyCount + 16);
    ASSERT_TRUE(meta_indexer_);
    auto *backend = ReplaceWithPrefixReadBackend();
    ASSERT_TRUE(backend);
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 8));
    meta_searcher_ = std::make_shared<MetaSearcher>(meta_indexer_, dummy_check_loc_data_exist, dummy_submit_del_req);

    auto make_location = [](const std::string &target_host) {
        const std::string location_id = "kvs#event_report_l1p5#mem#" + target_host;
        return std::make_shared<CacheLocation>(
            location_id,
            CacheLocationStatus::CLS_SERVING,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
            2,
            std::vector<LocationSpec>{LocationSpec("full_0", "event_report://" + target_host + "/mem"),
                                      LocationSpec("state_0", "event_report://" + target_host + "/mem")});
    };
    const auto location = make_location(host);
    const auto other_location = make_location(other_host);

    MetaSearcher::KeyVector keys(kKeyCount);
    std::iota(keys.begin(), keys.end(), 70000);
    CacheLocationMapVector location_maps(kKeyCount);
    for (auto &location_map : location_maps) {
        location_map.emplace(location->id(), location);
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, location_maps, properties).ec);

    const KeyType other_host_key = keys.back() + 1;
    CacheLocationMapVector other_location_map(1);
    other_location_map[0].emplace(other_location->id(), other_location);
    ASSERT_EQ(EC_OK,
              meta_indexer_
                  ->Put(request_context_.get(), MetaSearcher::KeyVector{other_host_key}, other_location_map, properties)
                  .ec);
    backend->SetFailedKey(keys[kFailureIndex]);

    std::vector<MetaSearcher::HostCacheMatch> matches;
    EXPECT_EQ(EC_TIMEOUT, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, false, {"mem"}, matches));
    EXPECT_TRUE(matches.empty());

    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full_0"}),
        LocationSpecGroup("L0", {"state_0"}),
    };
    EXPECT_EQ(
        EC_TIMEOUT,
        meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(), keys, false, {"mem"}, groups, matches));
    EXPECT_TRUE(matches.empty());

    // The same later backend failure is irrelevant once every candidate host
    // has already stopped inside the first probe. It must neither leak as an
    // RPC error nor cause the million-key-style suffix to be read.
    MetaSearcher::KeyVector early_stop_keys = keys;
    early_stop_keys[kHostStopIndex] = other_host_key;
    backend->ResetReadCounts();
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchByHost(request_context_.get(), early_stop_keys, false, {"mem"}, matches));
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ(host, matches[0].host_ip_port);
    EXPECT_EQ(static_cast<int64_t>(kHostStopIndex), matches[0].local);
    EXPECT_EQ(kProbeKeyCount, backend->CompactReadCount());

    backend->ResetReadCounts();
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchWithMambaByHost(
                  request_context_.get(), early_stop_keys, false, {"mem"}, groups, matches));
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ(host, matches[0].host_ip_port);
    EXPECT_EQ(static_cast<int64_t>(kHostStopIndex), matches[0].local);
    EXPECT_EQ(kProbeKeyCount, backend->CompactReadCount());
}

TEST_F(MetaSearcherTest, TestProgressiveHostPrefixIgnoresOnlyErrorsBeyondEveryCandidateStop) {
    constexpr size_t kKeyCount = 33000;
    constexpr size_t kFirstHostStop = 5000;
    constexpr size_t kLastHostStop = 25000;
    constexpr size_t kRequiredFailureIndex = 20000;
    constexpr size_t kIrrelevantFailureIndex = 30000;

    meta_searcher_.reset();
    meta_indexer_.reset();
    meta_indexer_ = CreateMetaIndexer(kKeyCount + 16);
    ASSERT_TRUE(meta_indexer_);
    auto *backend = ReplaceWithPrefixReadBackend();
    ASSERT_TRUE(backend);
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 4, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 8));
    meta_searcher_ = std::make_shared<MetaSearcher>(meta_indexer_, dummy_check_loc_data_exist, dummy_submit_del_req);

    const std::array<std::string, 2> hosts = {"first-stop-host:8080", "last-stop-host:8080"};
    std::array<CacheLocationConstPtr, 2> locations;
    for (size_t host_index = 0; host_index < hosts.size(); ++host_index) {
        const std::string location_id = "kvs#event_report_l1p5#mem#" + hosts[host_index];
        locations[host_index] = std::make_shared<CacheLocation>(
            location_id,
            CacheLocationStatus::CLS_SERVING,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
            2,
            std::vector<LocationSpec>{LocationSpec("full_0", "event_report://" + hosts[host_index] + "/mem"),
                                      LocationSpec("state_0", "event_report://" + hosts[host_index] + "/mem")});
    }

    MetaSearcher::KeyVector keys(kKeyCount);
    std::iota(keys.begin(), keys.end(), 500000);
    CacheLocationMapVector location_maps(kKeyCount);
    for (size_t key_index = 0; key_index < kKeyCount; ++key_index) {
        if (key_index < kFirstHostStop) {
            location_maps[key_index].emplace(locations[0]->id(), locations[0]);
        }
        if (key_index < kLastHostStop) {
            location_maps[key_index].emplace(locations[1]->id(), locations[1]);
        }
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, location_maps, properties).ec);

    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full_0"}),
        LocationSpecGroup("L0", {"state_0"}),
    };
    auto expect_success = [&] {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, false, {"mem"}, matches));
        ASSERT_EQ(2u, matches.size());
        EXPECT_EQ(kFirstHostStop, matches[0].local);
        EXPECT_EQ(kLastHostStop, matches[1].local);

        ASSERT_EQ(
            EC_OK,
            meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(), keys, false, {"mem"}, groups, matches));
        ASSERT_EQ(2u, matches.size());
        EXPECT_EQ(kFirstHostStop, matches[0].local);
        EXPECT_EQ(kLastHostStop, matches[1].local);
    };
    auto expect_timeout = [&] {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        EXPECT_EQ(EC_TIMEOUT, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, false, {"mem"}, matches));
        EXPECT_TRUE(matches.empty());
        EXPECT_EQ(
            EC_TIMEOUT,
            meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(), keys, false, {"mem"}, groups, matches));
        EXPECT_TRUE(matches.empty());
    };

    // This error is in a range that may already be in flight, but both hosts
    // have a proven shorter prefix. The speculative read must not fail the
    // request.
    backend->SetFailedKey(keys[kIrrelevantFailureIndex]);
    expect_success();

    // The second host still needs this key, so the same backend error class is
    // now part of the observable prefix and must be propagated.
    backend->SetFailedKey(keys[kRequiredFailureIndex]);
    expect_timeout();
}

TEST_F(MetaSearcherTest, TestHostPrefixQueryStopsPureLocalReadAfterFirstBoundedWindow) {
    auto *backend = ReplaceWithPrefixReadBackend();
    ASSERT_TRUE(backend);
    meta_indexer_->SetQueryExecutor(std::make_shared<QueryExecutor>(
        /*worker_count*/ 1, /*parallel_threshold*/ 64, /*chunk_size*/ 32, /*queue_capacity*/ 1));

    constexpr size_t kKeyCount = 8192;
    constexpr size_t kFirstHostMiss = 97;
    constexpr size_t kExpectedReadWindow = 4096;
    MetaSearcher::KeyVector keys(kKeyCount);
    std::iota(keys.begin(), keys.end(), 10200);
    CacheLocationMapVector location_maps(kKeyCount);
    for (size_t i = 0; i < kKeyCount; ++i) {
        const std::string host = i == kFirstHostMiss ? "other-host:8080" : "prefix-host:8080";
        const std::string location_id = "kvs#event_report_l1p5#mem#" + host;
        location_maps[i].emplace(location_id,
                                 std::make_shared<CacheLocation>(location_id,
                                                                 CacheLocationStatus::CLS_SERVING,
                                                                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                                                 1,
                                                                 std::vector<LocationSpec>{LocationSpec(
                                                                     "tp0", "event_report://" + host + "/mem")}));
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, location_maps, properties).ec);

    backend->ResetReadCounts();
    std::vector<MetaSearcher::HostCacheMatch> matches;
    ASSERT_EQ(EC_OK, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, false, {"mem"}, matches));
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ("prefix-host:8080", matches[0].host_ip_port);
    EXPECT_EQ(static_cast<int64_t>(kFirstHostMiss), matches[0].local);
    EXPECT_EQ(0u, backend->LocationValueReadCount());
    EXPECT_EQ(kExpectedReadWindow, backend->CompactReadCount());
}

TEST_F(MetaSearcherTest, TestPrefixMatchByHostSupportsMoreThanOnePresenceWord) {
    const MetaSearcher::KeyVector keys = {10020, 10021, 10022};
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks(keys.size());
    auto host_name = [](std::size_t index) {
        return std::string("host-") + (index < 10 ? "0" : "") + std::to_string(index) + ":8080";
    };
    for (std::size_t host_index = 0; host_index < 70; ++host_index) {
        const std::string host = host_name(host_index);
        const MetaSearcher::MergeLocationSpecsTask task{
            "kvs#event_report_l2#mem#" + host,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("tp0", "event_report://" + host + "/mem")},
        };
        tasks[0].push_back(task);
        if (host_index != 64) {
            tasks[1].push_back(task);
        }
        if (host_index != 63 && host_index != 64) {
            tasks[2].push_back(task);
        }
    }

    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), per_key_ec);

    std::vector<MetaSearcher::HostCacheMatch> matches;
    ASSERT_EQ(EC_OK, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, false, {"mem"}, matches));
    ASSERT_EQ(70u, matches.size());
    auto prefix_for = [&matches](const std::string &host) {
        const auto it = std::find_if(
            matches.begin(), matches.end(), [&host](const auto &match) { return match.host_ip_port == host; });
        return it == matches.end() ? int64_t{-1} : it->local;
    };
    EXPECT_EQ(3, prefix_for(host_name(0)));
    EXPECT_EQ(2, prefix_for(host_name(63)));
    EXPECT_EQ(1, prefix_for(host_name(64)));
    EXPECT_EQ(3, prefix_for(host_name(69)));
}

TEST_F(MetaSearcherTest, TestPrefixMatchByHostParallelPresenceMatrixMatchesReference) {
    constexpr std::size_t kHostCount = 70;
    constexpr std::size_t kKeyCount = 384;
    MetaSearcher::KeyVector keys;
    keys.reserve(kKeyCount);
    for (std::size_t key_index = 0; key_index < kKeyCount; ++key_index) {
        keys.push_back(11000 + key_index);
    }

    auto host_name = [](std::size_t index) {
        return std::string("parallel-host-") + (index < 10 ? "0" : "") + std::to_string(index) + ":8080";
    };
    std::vector<std::size_t> expected_prefixes(kHostCount);
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks(kKeyCount);
    for (std::size_t host_index = 0; host_index < kHostCount; ++host_index) {
        std::size_t prefix = 1 + (host_index * 83) % kKeyCount;
        if (host_index == 63) {
            prefix = 257;
        } else if (host_index == 64) {
            prefix = 1;
        } else if (host_index == 69) {
            prefix = kKeyCount;
        }
        expected_prefixes[host_index] = prefix;

        const std::string host = host_name(host_index);
        const MetaSearcher::MergeLocationSpecsTask task{
            "kvs#event_report_l2#mem#" + host,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("tp0", "event_report://" + host + "/mem")},
        };
        for (std::size_t key_index = 0; key_index < prefix; ++key_index) {
            tasks[key_index].push_back(task);
        }
    }

    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ(kKeyCount, per_key_ec.size());
    EXPECT_TRUE(std::all_of(per_key_ec.begin(), per_key_ec.end(), [](ErrorCode ec) { return ec == EC_OK; }));

    auto verify_matches = [&](const std::vector<MetaSearcher::HostCacheMatch> &matches, bool use_eagle_pop) {
        std::map<std::string, int64_t> actual;
        for (const auto &match : matches) {
            ASSERT_TRUE(actual.emplace(match.host_ip_port, match.local).second);
        }
        for (std::size_t host_index = 0; host_index < kHostCount; ++host_index) {
            const int64_t expected = static_cast<int64_t>(expected_prefixes[host_index]) - (use_eagle_pop ? 1 : 0);
            const auto it = actual.find(host_name(host_index));
            if (expected == 0) {
                EXPECT_EQ(actual.end(), it) << "host_index=" << host_index;
            } else {
                ASSERT_NE(actual.end(), it) << "host_index=" << host_index;
                EXPECT_EQ(expected, it->second) << "host_index=" << host_index;
            }
        }
    };

    std::vector<MetaSearcher::HostCacheMatch> matches;
    ASSERT_EQ(EC_OK, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, false, {"mem"}, matches));
    ASSERT_EQ(kHostCount, matches.size());
    verify_matches(matches, false);

    ASSERT_EQ(EC_OK, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, true, {"mem"}, matches));
    verify_matches(matches, true);

    ASSERT_EQ(EC_OK, meta_searcher_->PrefixMatchByHost(request_context_.get(), keys, false, {"disk"}, matches));
    EXPECT_TRUE(matches.empty());
}

TEST_F(MetaSearcherTest, TestBatchMergeLocationSpecsPreservesUntouchedSpecsAcrossGenerationChange) {
    const MetaSearcher::KeyVector keys = {10007};
    const std::string location_id = "kvs#event_report_l2#mem#127.0.0.1:8080";
    const std::string version_a = "00112233";
    const std::string version_b = "ffeeddcc";
    auto uri = [](const std::string &source, const std::string &version) {
        return "event_report://127.0.0.1:8080/mem?source=" + source + "&s_v=" + version;
    };

    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> seed_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", uri("old_linear", version_a)),
          LocationSpec("mamba_0", uri("old_mamba", version_a))}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), keys, seed_tasks, per_key_ec));

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("legacy", "event_report://127.0.0.1:8080/mem?source=legacy")}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));

    tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", uri("new_linear", version_b))}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    std::map<std::string, std::string> specs = MetaSearcherTestHelper::SpecUris(*location_maps[0].at(location_id));
    ASSERT_EQ(3u, specs.size());
    EXPECT_EQ(uri("new_linear", version_b), specs["linear_0"]);
    EXPECT_EQ(uri("old_mamba", version_a), specs["mamba_0"]);
    EXPECT_EQ("event_report://127.0.0.1:8080/mem?source=legacy", specs["legacy"]);

    tasks[0][0].specs = {
        LocationSpec("linear_0", uri("newer_linear", version_b)),
        LocationSpec("mamba_1", uri("new_mamba", version_b)),
    };
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));

    specs = MetaSearcherTestHelper::SpecUris(*location_maps[0].at(location_id));
    ASSERT_EQ(4u, specs.size());
    EXPECT_EQ(uri("newer_linear", version_b), specs["linear_0"]);
    EXPECT_EQ(uri("new_mamba", version_b), specs["mamba_1"]);
    EXPECT_EQ(uri("old_mamba", version_a), specs["mamba_0"]);
    EXPECT_EQ("event_report://127.0.0.1:8080/mem?source=legacy", specs["legacy"]);
}

TEST_F(MetaSearcherTest, TestBatchMergeLocationSpecsRejectsMixedOrMalformedSnapshotVersions) {
    const MetaSearcher::KeyVector keys = {10012};
    const std::string location_id = "kvs#event_report_l2#mem#127.0.0.1:8080";
    const std::string version_a = "00112233";
    const std::string version_b = "ffeeddcc";
    const std::string legacy_uri = "event_report://127.0.0.1:8080/mem?s_version=00112233445566778899aabbccddeeff";
    auto uri = [](const std::string &source, const std::string &version) {
        return "event_report://127.0.0.1:8080/mem?source=" + source + "&s_v=" + version;
    };

    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("baseline", uri("baseline", version_a))}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    const std::vector<std::vector<LocationSpec>> invalid_specs = {
        {},
        {
            LocationSpec("", "event_report://127.0.0.1:8080/mem"),
        },
        {
            LocationSpec("duplicate_name", "event_report://127.0.0.1:8080/mem?source=first"),
            LocationSpec("duplicate_name", "event_report://127.0.0.1:8080/mem?source=second"),
        },
        {
            LocationSpec("invalid_uri", "not a valid uri"),
        },
        {
            LocationSpec("valid", uri("valid", version_b)),
            LocationSpec("missing", "event_report://127.0.0.1:8080/mem?source=missing"),
        },
        {
            LocationSpec("valid", uri("valid", version_b)),
            LocationSpec("malformed", "event_report://127.0.0.1:8080/mem?source=malformed&s_v=not-a-token"),
        },
        {
            LocationSpec("version_a", uri("version_a", version_a)),
            LocationSpec("version_b", uri("version_b", version_b)),
        },
        {
            LocationSpec("duplicate",
                         "event_report://127.0.0.1:8080/mem?source=duplicate&s_v=" + version_b + "&s_v=" + version_b),
        },
        {
            LocationSpec("legacy", legacy_uri),
            LocationSpec("unversioned", "event_report://127.0.0.1:8080/mem"),
        },
        {
            LocationSpec("legacy", legacy_uri),
            LocationSpec("current", uri("current", version_b)),
        },
        {
            LocationSpec("duplicate", legacy_uri + "&s_version=00112233445566778899aabbccddeeff"),
        },
        {
            LocationSpec("both", legacy_uri + "&s_v=" + version_b),
        },
        {
            LocationSpec("short_legacy", "event_report://127.0.0.1:8080/mem?s_version=00112233"),
        },
        {
            LocationSpec("max_size", "event_report://127.0.0.1:8080/mem?size=18446744073709551615&s_v=" + version_b),
            LocationSpec("overflow_size", "event_report://127.0.0.1:8080/mem?size=1&s_v=" + version_b),
        },
    };

    for (const auto &specs : invalid_specs) {
        tasks[0][0].specs = specs;
        per_key_ec.clear();
        meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec);
        ASSERT_EQ((std::vector<ErrorCode>{EC_BADARGS}), per_key_ec);

        std::vector<CacheLocationMap> location_maps;
        BlockMask mask;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
        ASSERT_EQ(1u, location_maps.size());
        ASSERT_EQ(1u, location_maps[0].size());
        const CacheLocation &stored = *location_maps[0].at(location_id);
        ASSERT_EQ(1u, stored.SpecCount());
        EXPECT_EQ("baseline", stored.SpecName(0));
        EXPECT_EQ(uri("baseline", version_a), stored.SpecUriString(0));
    }

    const MetaSearcher::KeyVector new_keys = {10013};
    tasks[0][0].specs = invalid_specs.front();
    per_key_ec.clear();
    meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), new_keys, tasks, per_key_ec);
    ASSERT_EQ((std::vector<ErrorCode>{EC_BADARGS}), per_key_ec);
    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), new_keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    EXPECT_TRUE(location_maps.front().empty());

    // Replace performs the same validation as merge, before any key in the
    // batch is mutated. A valid sibling must therefore remain unwritten when
    // another task carries inconsistent snapshot metadata.
    const KeyVector replace_keys = {10014, 10015};
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks = {
        {{location_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("valid", uri("valid", version_a))}}},
        {{location_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
          CacheLocationStatus::CLS_SERVING,
          invalid_specs.back()}},
    };
    EXPECT_EQ(
        EC_BADARGS,
        meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), replace_keys, replace_tasks, per_key_ec));
    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS, EC_BADARGS}), per_key_ec);
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), replace_keys, mask, location_maps));
    ASSERT_EQ(2u, location_maps.size());
    EXPECT_TRUE(location_maps[0].empty());
    EXPECT_TRUE(location_maps[1].empty());
}

TEST_F(MetaSearcherTest, TestBatchMergeLocationSpecsRejectsOverflowAgainstExistingSpecs) {
    const MetaSearcher::KeyVector keys = {10016};
    const std::string location_id = "kvs#event_report_l2#mem#127.0.0.1:8080";
    const std::string version = "00112233";
    auto uri = [&version](const std::string &source, const std::string &size) {
        return "event_report://127.0.0.1:8080/mem?size=" + size + "&source=" + source + "&s_v=" + version;
    };
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("baseline", uri("baseline", "18446744073709551615"))}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    EXPECT_EQ(std::numeric_limits<std::uint64_t>::max(),
              meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    // Both requests are independently valid. The second one must still be
    // rejected because the final merged location would overflow uint64_t.
    tasks[0][0].specs = {LocationSpec("new_spec", uri("new_spec", "1"))};
    meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec);
    ASSERT_EQ((std::vector<ErrorCode>{EC_BADARGS}), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    const CacheLocation &stored = *location_maps[0].at(location_id);
    ASSERT_EQ(1u, stored.SpecCount());
    EXPECT_EQ("baseline", stored.SpecName(0));
    EXPECT_EQ(uri("baseline", "18446744073709551615"), stored.SpecUriString(0));
    EXPECT_EQ(std::numeric_limits<std::uint64_t>::max(),
              meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(MetaSearcherTest, TestConcurrentSnapshotReplaceIsAtomicAndSameTokenDeltasDoNotLoseUpdates) {
    const int64_t key = 10011;
    const std::string location_id = "kvs#event_report_l2#mem#127.0.0.1:8080";
    constexpr size_t kSnapshotContenders = 12;

    std::promise<void> replace_start;
    auto replace_signal = replace_start.get_future().share();
    std::vector<std::future<std::pair<ErrorCode, std::vector<ErrorCode>>>> replace_futures;
    replace_futures.reserve(kSnapshotContenders);
    for (size_t i = 0; i < kSnapshotContenders; ++i) {
        replace_futures.push_back(std::async(std::launch::async, [&, i] {
            replace_signal.wait();
            const std::string generation = std::to_string(i);
            const std::string token = std::string(7, '0') + "0123456789ab"[i];
            const std::string uri_prefix =
                "event_report://127.0.0.1:8080/mem?generation=" + generation + "&s_v=" + token;
            std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> tasks = {{
                {location_id,
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CacheLocationStatus::CLS_SERVING,
                 {LocationSpec("tp0", uri_prefix), LocationSpec("tp1", uri_prefix)}},
            }};
            std::vector<ErrorCode> per_key_ec;
            RequestContext context("concurrent_replace_" + generation);
            const ErrorCode ec = meta_searcher_->BatchReplaceLocationSpecs(&context, {key}, tasks, per_key_ec);
            return std::make_pair(ec, per_key_ec);
        }));
    }
    replace_start.set_value();
    for (auto &future : replace_futures) {
        ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(2)));
        const auto [ec, per_key_ec] = future.get();
        EXPECT_EQ(EC_OK, ec);
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    }

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    const CacheLocation &replaced = *location_maps[0].at(location_id);
    ASSERT_EQ(2u, replaced.SpecCount());
    SnapshotUriInfo first_info, second_info;
    ASSERT_TRUE(SnapshotUriUtils::ParseSnapshotUriInfo(replaced.SpecUriString(0), first_info));
    ASSERT_TRUE(SnapshotUriUtils::ParseSnapshotUriInfo(replaced.SpecUriString(1), second_info));
    EXPECT_EQ(first_info.version, second_info.version);
    EXPECT_EQ(DataStorageUri(replaced.SpecUriString(0)).GetParam("generation"),
              DataStorageUri(replaced.SpecUriString(1)).GetParam("generation"));

    constexpr size_t kDeltaWriters = 8;
    std::promise<void> merge_start;
    auto merge_signal = merge_start.get_future().share();
    std::vector<std::future<std::pair<ErrorCode, std::vector<ErrorCode>>>> merge_futures;
    merge_futures.reserve(kDeltaWriters);
    for (size_t i = 0; i < kDeltaWriters; ++i) {
        merge_futures.push_back(std::async(std::launch::async, [&, i] {
            merge_signal.wait();
            const std::string index = std::to_string(i);
            const std::string uri = "event_report://127.0.0.1:8080/mem?delta=" + index + "&s_v=" + first_info.version;
            std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
                {location_id,
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CacheLocationStatus::CLS_SERVING,
                 {LocationSpec("delta_" + index, uri)}},
            }};
            std::vector<ErrorCode> per_key_ec;
            RequestContext context("concurrent_merge_" + index);
            const ErrorCode ec = meta_searcher_->BatchMergeLocationSpecs(&context, {key}, tasks, per_key_ec);
            return std::make_pair(ec, per_key_ec);
        }));
    }
    merge_start.set_value();
    for (auto &future : merge_futures) {
        ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(2)));
        const auto [ec, per_key_ec] = future.get();
        EXPECT_EQ(EC_OK, ec);
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    }

    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    const CacheLocation &merged = *location_maps[0].at(location_id);
    ASSERT_EQ(2u + kDeltaWriters, merged.SpecCount());
    std::set<std::string> names;
    for (size_t i = 0; i < merged.SpecCount(); ++i) {
        SnapshotUriInfo info;
        ASSERT_TRUE(SnapshotUriUtils::ParseSnapshotUriInfo(merged.SpecUriString(i), info));
        EXPECT_EQ(first_info.version, info.version);
        names.insert(merged.SpecName(i));
    }
    EXPECT_EQ(2u + kDeltaWriters, names.size());
}

TEST_F(MetaSearcherTest, TestBatchMergeLocationSpecsCreatesLocationWithMultipleSpecs) {
    MetaSearcher::KeyVector keys = {10002};
    const std::string location_id = "event_report#mem#127.0.0.1:8080";

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem"),
          LocationSpec("linear_1", "event_report://127.0.0.1:8080/mem")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    const auto &loc = location_maps[0].at(location_id);
    ASSERT_TRUE(loc);
    EXPECT_EQ(2u, loc->spec_size());
    ASSERT_EQ(2u, loc->SpecCount());
}

TEST_F(MetaSearcherTest, TestMergeAndReplaceLocationSpecsKeepStorageUsageExact) {
    const MetaSearcher::KeyVector keys = {10006};
    const std::string location_id = "event_report#mem#127.0.0.1:8080";
    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem?size=10")}},
    }};

    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));
    EXPECT_EQ(10u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    // An at-least-once retry overwrites the same named spec and must not count
    // the bytes twice.
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));
    EXPECT_EQ(10u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    merge_tasks[0][0].specs.emplace_back("full_3", "event_report://127.0.0.1:8080/mem?size=5");
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));
    EXPECT_EQ(15u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem?size=7")}},
    }};
    replace_tasks[0][0].specs[0].set_checksum("0");
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), keys, replace_tasks, per_key_ec));
    EXPECT_EQ(7u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), keys, replace_tasks, per_key_ec));
    EXPECT_EQ(7u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    // Generic flat input remains retryable; the validated snapshot path can
    // consume its URI while preserving replacement and usage semantics.
    std::vector<MetaSearcher::ReplaceLocationSpecsTask> flat_tasks{replace_tasks[0][0]};
    const uint32_t shared_name_id = flat_tasks[0].specs[0].name_id();
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchReplaceLocationSpecsFlat(request_context_.get(), keys, {0, 1}, flat_tasks, per_key_ec));
    EXPECT_EQ(replace_tasks[0][0].specs[0].uri(), flat_tasks[0].specs[0].uri());
    flat_tasks[0].prevalidated_total_size = MetaSearcher::PrevalidatedTotalSize(7);
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchReplaceLocationSpecsFlat(request_context_.get(), keys, {0, 1}, flat_tasks, per_key_ec));
    EXPECT_TRUE(flat_tasks[0].specs[0].uri().empty());
    EXPECT_EQ("linear_0", flat_tasks[0].specs[0].name());
    EXPECT_EQ(shared_name_id, flat_tasks[0].specs[0].name_id());
    EXPECT_EQ(7u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    // A location id has stable storage ownership.  Rejecting a type mutation
    // must leave both the stored location and per-type accounting unchanged.
    replace_tasks[0][0].type = DataStorageType::DATA_STORAGE_TYPE_NFS;
    EXPECT_EQ(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), keys, replace_tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_BADARGS}), per_key_ec);
    EXPECT_EQ(7u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
    EXPECT_EQ(0u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS));

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps.front().size());
    const auto &replaced_location = location_maps.front().at(location_id);
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, replaced_location->type());
    ASSERT_EQ(1u, replaced_location->SpecCount());
    EXPECT_EQ(&replace_tasks[0][0].specs[0].name(), &replaced_location->SpecName(0));
    EXPECT_TRUE(replaced_location->HasSpecChecksum(0));
    EXPECT_EQ("0", replaced_location->SpecChecksum(0));
    std::uint64_t validated_size = 0;
    ASSERT_TRUE(replaced_location->GetValidatedTotalSize(validated_size));
    EXPECT_EQ(7u, validated_size);
}

TEST_F(MetaSearcherTest, TestMaintenanceDeleteSyncsPendingWriteBeforeExpectedValueRead) {
    auto *backend = ReplaceWithMaintenanceBarrierBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType key = 10027;
    const std::string location_id = "kvs#event_report_l2#mem#barrier:8080";
    auto make_location = [&location_id](const std::string &source) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(location_id);
        location->set_status(CLS_SERVING);
        location->set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        location->set_spec_size(1);
        location->set_location_specs(
            {LocationSpec("linear_0", "event_report://barrier:8080/mem?source=" + source + "&size=7")});
        return location;
    };

    const auto old_location = make_location("old");
    CacheLocationMapVector initial_locations(1);
    initial_locations.front().emplace(location_id, old_location);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial_locations, properties).ec);

    const auto new_location = make_location("new");
    backend->QueueReplacement(key, new_location);
    backend->ResetEvents();

    std::vector<std::vector<ErrorCode>> delete_results;
    EXPECT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   {key},
                                                   {{location_id}},
                                                   delete_results,
                                                   {{old_location->ToJsonString()}},
                                                   false,
                                                   false,
                                                   true,
                                                   false));
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_MISMATCH}}), delete_results);
    EXPECT_EQ((std::vector<std::string>{"sync", "read"}), backend->Events());

    LocationsPerKey current_locations;
    const auto current_results = backend->MetaLocalBackend::GetLocationsForMaintenance(
        request_context_.get(), {key}, {{location_id}}, current_locations);
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), current_results);
    ASSERT_EQ(1u, current_locations.size());
    ASSERT_EQ(1u, current_locations.front().size());
    ASSERT_TRUE(current_locations.front().front());
    EXPECT_EQ(new_location->ToJsonString(), current_locations.front().front()->ToJsonString());
}

TEST_F(MetaSearcherTest, TestMaintenanceDeleteSyncsAcceptedDeleteBeforeShardFenceRelease) {
    auto *backend = ReplaceWithMaintenanceBarrierBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType key = 10028;
    const std::string location_id = "kvs#event_report_l2#mem#post-barrier:8080";
    auto location = std::make_shared<CacheLocation>();
    location->set_id(location_id);
    location->set_status(CLS_SERVING);
    location->set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    location->set_spec_size(1);
    location->set_location_specs(
        {LocationSpec("linear_0", "event_report://post-barrier:8080/mem?source=current&size=7")});
    CacheLocationMapVector initial_locations(1);
    initial_locations.front().emplace(location_id, location);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial_locations, properties).ec);
    backend->ResetEvents();

    std::vector<std::vector<ErrorCode>> delete_results;
    EXPECT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   {key},
                                                   {{location_id}},
                                                   delete_results,
                                                   {{location->ToJsonString()}},
                                                   false,
                                                   false,
                                                   true,
                                                   false));
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), delete_results);
    EXPECT_EQ((std::vector<std::string>{"sync", "read", "delete_key", "sync"}), backend->Events());
}

TEST_F(MetaSearcherTest, TestCachedMaintenanceDeleteUsesHotMutationInsteadOfPostSync) {
    auto *backend = ReplaceWithCachedMaintenanceBarrierBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType key = 10130;
    const std::string location_id = "kvs#event_report_l2#mem#cached-barrier:8080";
    auto location = std::make_shared<CacheLocation>();
    location->set_id(location_id);
    location->set_status(CLS_SERVING);
    location->set_type(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
    location->set_spec_size(1);
    location->set_location_specs(
        {LocationSpec("linear_0", "event_report://cached-barrier:8080/mem?source=current&size=7")});
    CacheLocationMapVector initial_locations(1);
    initial_locations.front().emplace(location_id, location);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial_locations, properties).ec);
    backend->ResetEvents();

    std::vector<std::vector<ErrorCode>> delete_results;
    EXPECT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   {key},
                                                   {{location_id}},
                                                   delete_results,
                                                   {{location->ToJsonString()}},
                                                   false,
                                                   false,
                                                   true,
                                                   false));
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), delete_results);
    EXPECT_EQ((std::vector<std::string>{"delete_key"}), backend->Events());
}

TEST_F(MetaSearcherTest, TestMaintenanceDeleteAccountsAcceptedMutationWhenPostSyncFails) {
    auto *backend = ReplaceWithMaintenanceBarrierBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType key = 10029;
    const std::string location_id = "kvs#event_report_l2#mem#post-sync-failure:8080";
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://post-sync-failure:8080/mem?size=17")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, merge_tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);
    ASSERT_EQ(1u, meta_indexer_->GetKeyCount());
    ASSERT_EQ(17u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps.front().count(location_id));
    const std::string expected_value = location_maps.front().at(location_id)->ToJsonString();

    backend->ResetEvents();
    backend->FailSyncCall(2);
    std::vector<std::vector<ErrorCode>> delete_results;
    EXPECT_EQ(EC_ERROR,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   {key},
                                                   {{location_id}},
                                                   delete_results,
                                                   {{expected_value}},
                                                   true,
                                                   true,
                                                   true,
                                                   false));
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), delete_results);
    EXPECT_EQ((std::vector<std::string>{"sync", "read", "delete_key", "sync"}), backend->Events());
    EXPECT_EQ(0u, meta_indexer_->GetKeyCount());
    EXPECT_EQ(0u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    // The aggregate error asks the caller to retry. Once the accepted delete
    // is visible, that retry converges as NOENT and must not account twice.
    backend->FailSyncCall(0);
    backend->ResetEvents();
    EXPECT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   {key},
                                                   {{location_id}},
                                                   delete_results,
                                                   {{expected_value}},
                                                   true,
                                                   true,
                                                   true,
                                                   false));
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}}), delete_results);
    EXPECT_EQ(0u, meta_indexer_->GetKeyCount());
    EXPECT_EQ(0u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(MetaSearcherTest, TestConditionalDeleteDoesNotRemoveRefreshedStableLocation) {
    const MetaSearcher::KeyVector keys = {10008};
    const std::string location_id = "kvs#event_report_l2#mem#127.0.0.8:8080";
    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.8:8080/mem?source=old&size=11")}},
    }};
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), keys, replace_tasks, per_key_ec));

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    const std::string stale_expected_value = location_maps[0].at(location_id)->ToJsonString();

    // Simulate a new lifecycle refreshing the stable location id after the
    // old host-cleanup scan captured its value.
    replace_tasks[0][0].specs = {
        LocationSpec("linear_0", "event_report://127.0.0.8:8080/mem?source=new&size=13"),
    };
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), keys, replace_tasks, per_key_ec));

    LocationIdsPerKey location_ids = {{location_id}};
    std::vector<std::vector<ErrorCode>> delete_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   keys,
                                                   location_ids,
                                                   delete_results,
                                                   {{stale_expected_value}},
                                                   true,
                                                   true,
                                                   true,
                                                   false));
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_MISMATCH}}), delete_results);

    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps[0].count(location_id));
    EXPECT_NE(std::string::npos, location_maps[0].at(location_id)->SpecUriString(0).find("source=new"));
    EXPECT_EQ(13u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));

    const std::string current_expected_value = location_maps[0].at(location_id)->ToJsonString();
    const auto expect_force_delete_rejected = [&](const std::vector<std::vector<std::string>> &expected_values,
                                                  bool adjust_storage_usage,
                                                  bool maintenance_no_touch) {
        std::vector<std::vector<ErrorCode>> results;
        const ErrorCode ec = meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                                  keys,
                                                                  location_ids,
                                                                  results,
                                                                  expected_values,
                                                                  adjust_storage_usage,
                                                                  false,
                                                                  maintenance_no_touch,
                                                                  true);
        EXPECT_EQ(EC_BADARGS, ec);
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_BADARGS}}), results);
    };
    expect_force_delete_rejected({{current_expected_value}}, false, false);
    expect_force_delete_rejected({}, false, /*maintenance_no_touch=*/true);
    expect_force_delete_rejected({}, /*adjust_storage_usage=*/true, false);

    ASSERT_EQ(EC_BADARGS,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   keys,
                                                   location_ids,
                                                   delete_results,
                                                   {{current_expected_value}, {}},
                                                   true,
                                                   true,
                                                   true,
                                                   false));
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   keys,
                                                   location_ids,
                                                   delete_results,
                                                   {{current_expected_value}},
                                                   true,
                                                   true,
                                                   true,
                                                   false));
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), delete_results);

    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    EXPECT_TRUE(location_maps[0].empty());
    EXPECT_EQ(0u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(MetaSearcherTest, TestCleanupLocationsByHostSkipsKeysWithoutMatchingLocation) {
    const MetaSearcher::KeyVector keys = {10009, 10010, 10011};
    const std::string target_suffix = "#127.0.0.9:8080";
    const std::string target_location = "kvs#event_report_l2#mem" + target_suffix;
    const std::string other_location = "kvs#event_report_l2#mem#127.0.0.10:8080";
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks = {
        {{
            target_location,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("target_0", "event_report://127.0.0.9:8080/mem?size=3")},
        }},
        {{
            other_location,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("other_0", "event_report://127.0.0.10:8080/mem?size=5")},
        }},
        {
            {
                target_location,
                DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                CacheLocationStatus::CLS_SERVING,
                {LocationSpec("target_1", "event_report://127.0.0.9:8080/mem?size=7")},
            },
            {
                other_location,
                DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                CacheLocationStatus::CLS_SERVING,
                {LocationSpec("other_1", "event_report://127.0.0.10:8080/mem?size=11")},
            },
        },
    };
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), keys, replace_tasks, per_key_ec));
    ASSERT_EQ(EC_OK,
              meta_searcher_->CleanupLocationsByHost(request_context_.get(),
                                                     target_suffix,
                                                     DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                                     /*scan_batch_size=*/1000));

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(3u, location_maps.size());
    EXPECT_TRUE(location_maps[0].empty());
    ASSERT_EQ(1u, location_maps[1].size());
    EXPECT_EQ(1u, location_maps[1].count(other_location));
    ASSERT_EQ(1u, location_maps[2].size());
    EXPECT_EQ(1u, location_maps[2].count(other_location));
    EXPECT_EQ(16u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2));
}

TEST_F(MetaSearcherTest, TestBatchMergeLocationSpecsContinuesMergeAfterPartialBlockFailure) {
    auto faulty_backend = ReplaceWithFaultyBackend();
    ASSERT_NE(nullptr, faulty_backend);

    const int64_t merge_key = 10004;
    const int64_t failed_key = 10005;
    const std::string location_id = "event_report#mem#127.0.0.1:8080";
    const std::string failed_location_id = "event_report#mem#127.0.0.2:8080";

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> seed_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {merge_key}, seed_tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), per_key_ec);

    faulty_backend->SetFailedKey(failed_key);
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks = {
        {{location_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("full_3", "event_report://127.0.0.1:8080/mem")}}},
        {{failed_location_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("linear_0", "event_report://127.0.0.2:8080/mem")}}},
    };

    EXPECT_EQ(EC_PARTIAL_OK,
              meta_searcher_->BatchMergeLocationSpecs(
                  request_context_.get(), {merge_key, failed_key}, merge_tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_ERROR}), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {merge_key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());

    std::set<std::string> spec_names;
    const CacheLocation &remaining = *location_maps[0].at(location_id);
    for (size_t i = 0; i < remaining.SpecCount(); ++i) {
        spec_names.insert(remaining.SpecName(i));
    }
    ASSERT_EQ((std::set<std::string>{"linear_0", "full_3"}), spec_names);
}

TEST_F(MetaSearcherTest, TestBatchDeleteLocationSpecsPartialDelete) {
    MetaSearcher::KeyVector keys = {10003};
    const std::string location_id = "event_report#mem#127.0.0.1:8080";

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem"),
          LocationSpec("linear_1", "event_report://127.0.0.1:8080/mem"),
          LocationSpec("full_3", "event_report://127.0.0.1:8080/mem")}},
    }};
    merge_tasks[0][0].specs[0].set_checksum("101");
    merge_tasks[0][0].specs[1].set_checksum("102");
    merge_tasks[0][0].specs[2].set_checksum("103");
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));

    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> delete_tasks = {{
        {location_id, {"linear_0"}},
    }};
    std::vector<std::vector<ErrorCode>> delete_results;
    int64_t location_delta = 0;
    auto remove_specs = [&] {
        return meta_searcher_->BatchDeleteLocationSpecs(
            request_context_.get(), keys, delete_tasks, delete_results, nullptr, nullptr, nullptr, &location_delta);
    };
    ASSERT_EQ(EC_OK, remove_specs());
    EXPECT_EQ(0, location_delta);
    ASSERT_EQ(1u, delete_results.size());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), delete_results[0]);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    std::set<std::string> spec_names;
    std::map<std::string, std::string> spec_checksums;
    const CacheLocation &remaining = *location_maps[0].at(location_id);
    for (size_t i = 0; i < remaining.SpecCount(); ++i) {
        spec_names.insert(remaining.SpecName(i));
        if (remaining.SpecName(i) == "linear_1") {
            EXPECT_EQ(&merge_tasks[0][0].specs[1].name(), &remaining.SpecName(i));
        }
        ASSERT_TRUE(remaining.HasSpecChecksum(i));
        spec_checksums.emplace(remaining.SpecName(i), remaining.SpecChecksum(i));
    }
    ASSERT_EQ((std::set<std::string>{"linear_1", "full_3"}), spec_names);
    EXPECT_EQ((std::map<std::string, std::string>{{"linear_1", "102"}, {"full_3", "103"}}), spec_checksums);
    EXPECT_EQ(2u, location_maps[0].at(location_id)->spec_size());
    EXPECT_TRUE(location_maps[0].at(location_id)->HasValidatedLocationSpecs());

    delete_tasks = {{
        {location_id, {"linear_1", "full_3"}},
    }};
    ASSERT_EQ(EC_OK, remove_specs());
    EXPECT_EQ(-1, location_delta);
    ASSERT_EQ(1u, delete_results.size());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), delete_results[0]);
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    EXPECT_TRUE(location_maps[0].empty());

    delete_tasks = {{
        {location_id, {}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));
    ASSERT_EQ(EC_OK, remove_specs());
    EXPECT_EQ(-1, location_delta);
    ASSERT_EQ(1u, delete_results.size());
    ASSERT_EQ((std::vector<ErrorCode>{EC_BADARGS}), delete_results[0]);
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    EXPECT_FALSE(location_maps[0].empty());
}

namespace {

// 排空副本用例的公共形状：同一 storage 上的一个 location，spec 名与 URI 显式给出，
// 便于构造「同名但 URI 已变」和「部分 spec 被搬走」两种情形。
CacheLocationConstPtr MakeDrainLocation(const std::string &id,
                                        CacheLocationStatus status,
                                        const std::vector<std::pair<std::string, std::string>> &specs,
                                        int64_t create_time) {
    std::vector<LocationSpec> location_specs;
    location_specs.reserve(specs.size());
    for (const auto &[name, uri] : specs) {
        location_specs.emplace_back(name, uri);
    }
    auto location = std::make_shared<CacheLocation>(
        id, status, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, location_specs.size(), location_specs);
    location->set_create_time(create_time);
    location->set_validated_total_size(1024 * location_specs.size());
    return location;
}

std::string DrainUri(int64_t block_key, uint16_t node_id) {
    return "tair_mempool://pace_01/" + std::to_string(block_key) + "?size=1024&node_id=" + std::to_string(node_id);
}

std::set<std::string> SpecNameSet(const CacheLocation &location) {
    std::set<std::string> names;
    for (size_t i = 0; i < location.SpecCount(); ++i) {
        names.insert(location.SpecName(i));
    }
    return names;
}

} // namespace

// 单 location 模型：一次 targeted RMW 把源与目标两行的 spec 集合交换。源换入新 GA 地址后
// 单独覆盖整个 block，目标成为持有被放弃旧地址的 DELETING tombstone，随后仅删元数据地退休。
// 不变量：任意时刻每个已分配 GA 恰好被一行元数据引用。
TEST_F(MetaSearcherTest, TestAdoptReplicaSwapsSpecsIntoSource) {
    const KeyType key = 10031;
    const int64_t create_time = 4321;
    const auto source =
        MakeDrainLocation("src_31",
                          CLS_SERVING,
                          {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}, {"TP2", DrainUri(key, 3)}},
                          create_time);
    const auto replica = MakeDrainLocation("dst_31", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_31", source);
    initial.front().emplace("dst_31", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);
    // 源 3072 + 目标 1024，两份分配都真实存在。
    meta_indexer_->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 4096);

    std::vector<CacheLocationMap> before;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, before));
    const CacheLocationConstPtr held_source = before[0].at("src_31");
    const std::string pre_swap_value = held_source->ToJsonString();
    ASSERT_EQ(3u, held_source->SpecCount());

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_31";
    task.dst_location_id = "dst_31";
    task.src_create_time = create_time;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_OK, results[0].ec);
    EXPECT_EQ(1u, results[0].rewritten_spec_count);
    EXPECT_EQ(3u, results[0].source_spec_count);
    EXPECT_FALSE(results[0].already_adopted);
    ASSERT_EQ(1u, results[0].adopted_specs.size());
    EXPECT_EQ("TP1", results[0].adopted_specs[0].name());
    EXPECT_EQ(DrainUri(key, 9), results[0].adopted_specs[0].uri());
    EXPECT_EQ(1024u, results[0].tombstone_bytes);

    std::vector<CacheLocationMap> after;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, after));
    ASSERT_EQ(2u, after[0].size());
    const CacheLocation &adopted = *after[0].at("src_31");
    const CacheLocation &tombstone = *after[0].at("dst_31");
    // 源：id、create_time、分片个数与顺序都不变，只有被搬名字换了地址。
    EXPECT_EQ("src_31", adopted.id());
    EXPECT_EQ(create_time, adopted.create_time());
    EXPECT_EQ(CLS_SERVING, adopted.status());
    ASSERT_EQ(3u, adopted.SpecCount());
    EXPECT_EQ(3u, adopted.spec_size());
    EXPECT_EQ("TP0", adopted.SpecName(0));
    EXPECT_EQ("TP1", adopted.SpecName(1));
    EXPECT_EQ("TP2", adopted.SpecName(2));
    EXPECT_EQ(DrainUri(key, 1), adopted.SpecUriString(0));
    EXPECT_EQ(DrainUri(key, 9), adopted.SpecUriString(1));
    EXPECT_EQ(DrainUri(key, 3), adopted.SpecUriString(2));
    std::uint64_t validated = 0;
    ASSERT_TRUE(adopted.GetValidatedTotalSize(validated));
    EXPECT_EQ(3072u, validated);
    // tombstone：DELETING，持有被放弃的旧地址。DELETING 既触发强制持久入队，
    // 也被写存在性计数排除，不会把 block 误判为已缓存。
    EXPECT_EQ(CLS_DELETING, tombstone.status());
    ASSERT_EQ(1u, tombstone.SpecCount());
    EXPECT_EQ("TP1", tombstone.SpecName(0));
    EXPECT_EQ(DrainUri(key, 2), tombstone.SpecUriString(0));
    // 交换用量中性：两行各自的分片字节多重集不变。
    EXPECT_EQ(4096u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    // COW：已交出的快照不受影响。
    EXPECT_EQ(3u, held_source->SpecCount());
    EXPECT_EQ(DrainUri(key, 2), held_source->SpecUriString(1));
    EXPECT_NE(pre_swap_value, adopted.ToJsonString());

    // 退休 tombstone：仅删元数据，扣减一次它的字节。终态只剩一个 location。
    std::vector<std::vector<ErrorCode>> cad_results;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchCADLocationStatus(
            request_context_.get(), {key}, {{MetaSearcher::LocationCADTask{"dst_31", CLS_DELETING}}}, cad_results));
    ASSERT_EQ(1u, cad_results.size());
    ASSERT_EQ(1u, cad_results[0].size());
    EXPECT_EQ(EC_OK, cad_results[0][0]);
    std::vector<CacheLocationMap> final_maps;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, final_maps));
    ASSERT_EQ(1u, final_maps[0].size());
    EXPECT_EQ(3072u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    // 读路径：单个 location 即覆盖整个 block，且被搬分片指向健康节点。
    CacheLocationVector out;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), {key}, out, &policy_));
    ASSERT_EQ(1u, out.size());
    EXPECT_EQ((std::set<std::string>{"TP0", "TP1", "TP2"}), SpecNameSet(*out[0]));
    EXPECT_EQ(DrainUri(key, 9), out[0]->SpecUriString(1));
}

// 全部分片都被搬走：终态同样只有一个 location，源持有全部新地址。
TEST_F(MetaSearcherTest, TestAdoptReplicaFullSetLeavesSingleLocation) {
    const KeyType key = 10032;
    const auto source =
        MakeDrainLocation("src_32", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    const auto replica =
        MakeDrainLocation("dst_32", CLS_WRITING, {{"TP0", DrainUri(key, 8)}, {"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_32", source);
    initial.front().emplace("dst_32", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);
    meta_indexer_->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 4096);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_32";
    task.dst_location_id = "dst_32";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP0", DrainUri(key, 1)), LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_OK, results[0].ec);
    EXPECT_EQ(2u, results[0].rewritten_spec_count);
    EXPECT_EQ(2u, results[0].source_spec_count);
    EXPECT_EQ(2048u, results[0].tombstone_bytes);

    std::vector<std::vector<ErrorCode>> cad_results;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchCADLocationStatus(
            request_context_.get(), {key}, {{MetaSearcher::LocationCADTask{"dst_32", CLS_DELETING}}}, cad_results));
    std::vector<CacheLocationMap> final_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, final_maps));
    ASSERT_EQ(1u, final_maps[0].size());
    const CacheLocation &only = *final_maps[0].at("src_32");
    EXPECT_EQ(DrainUri(key, 8), only.SpecUriString(0));
    EXPECT_EQ(DrainUri(key, 9), only.SpecUriString(1));
    EXPECT_EQ(2048u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
}

// 幂等：交换落地后重放走 DONE 分支不写；退休后再重放走目标缺失分支；CAD 重放不重复扣减。
TEST_F(MetaSearcherTest, TestAdoptReplicaIsIdempotentAcrossReplay) {
    const KeyType key = 10033;
    const auto source =
        MakeDrainLocation("src_33", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    const auto replica = MakeDrainLocation("dst_33", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_33", source);
    initial.front().emplace("dst_33", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);
    meta_indexer_->AddStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, 3072);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_33";
    task.dst_location_id = "dst_33";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(EC_OK, results[0].ec);
    ASSERT_EQ(1u, results[0].rewritten_spec_count);

    // 重放：目标已是 DELETING 且持有旧地址，源已持有新地址 → DONE，不写。
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_OK, results[0].ec);
    EXPECT_TRUE(results[0].already_adopted);
    EXPECT_EQ(0u, results[0].rewritten_spec_count);
    EXPECT_EQ(1024u, results[0].tombstone_bytes);
    std::vector<CacheLocationMap> maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    EXPECT_EQ(DrainUri(key, 9), maps[0].at("src_33")->SpecUriString(1));
    EXPECT_EQ(3072u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));

    // 退休后再重放：目标行已不存在 → 同样报 already_adopted，源不动。
    std::vector<std::vector<ErrorCode>> cad_results;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchCADLocationStatus(
            request_context_.get(), {key}, {{MetaSearcher::LocationCADTask{"dst_33", CLS_DELETING}}}, cad_results));
    EXPECT_EQ(EC_OK, cad_results[0][0]);
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    EXPECT_EQ(EC_OK, results[0].ec);
    EXPECT_TRUE(results[0].already_adopted);
    // CAD 重放：行已不在，返回 EC_NOENT，不得再扣减。
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchCADLocationStatus(
            request_context_.get(), {key}, {{MetaSearcher::LocationCADTask{"dst_33", CLS_DELETING}}}, cad_results));
    EXPECT_EQ(EC_NOENT, cad_results[0][0]);
    EXPECT_EQ(2048u, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL));
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    ASSERT_EQ(1u, maps[0].size());
    EXPECT_EQ(DrainUri(key, 9), maps[0].at("src_33")->SpecUriString(1));
}

// 源 create_time 不符、目标已 SERVING、源上同名但 URI 已变：一律拒绝且不写任何内容。
TEST_F(MetaSearcherTest, TestAdoptReplicaRejectsStaleSourceAndForeignUri) {
    const KeyType key = 10034;
    const auto source =
        MakeDrainLocation("src_34", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 7)}}, 4321);
    const auto replica = MakeDrainLocation("dst_34", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_34", source);
    initial.front().emplace("dst_34", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_34";
    task.dst_location_id = "dst_34";
    task.src_create_time = 4321;
    // 名称相同但 URI 指向另一个节点：不是本次搬走的那一份。
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    ASSERT_EQ(1u, results.size());
    EXPECT_NE(EC_OK, results[0].ec);
    EXPECT_EQ(0u, results[0].rewritten_spec_count);
    std::vector<CacheLocationMap> maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    EXPECT_EQ(CLS_WRITING, maps[0].at("dst_34")->status());
    EXPECT_EQ(DrainUri(key, 7), maps[0].at("src_34")->SpecUriString(1));

    // create_time 不符：源已被并发改写，拒绝。
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 7))};
    task.src_create_time = 1;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    EXPECT_NE(EC_OK, results[0].ec);
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    EXPECT_EQ(CLS_WRITING, maps[0].at("dst_34")->status());

    // 目标已 SERVING（不是本次复制的在途目标）：拒绝。
    task.src_create_time = 4321;
    auto serving_replica = std::make_shared<CacheLocation>(*replica);
    serving_replica->set_status(CLS_SERVING);
    CacheLocationMapVector replacement(1);
    replacement.front().emplace("src_34", source);
    replacement.front().emplace("dst_34", serving_replica);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, replacement, properties).ec);
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    EXPECT_NE(EC_OK, results[0].ec);
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    EXPECT_EQ(DrainUri(key, 7), maps[0].at("src_34")->SpecUriString(1));
}

// 按 name_id 匹配而非下标：目标的分片顺序与源不同（批量分配按 size 分组，迭代序不定），
// 交换后源必须保持自身的分片顺序。
TEST_F(MetaSearcherTest, TestAdoptReplicaMatchesByNameNotIndex) {
    const KeyType key = 10035;
    const auto source = MakeDrainLocation(
        "src_35", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}, {"TP2", DrainUri(key, 3)}}, 4321);
    // 目标顺序故意与源相反。
    const auto replica =
        MakeDrainLocation("dst_35", CLS_WRITING, {{"TP2", DrainUri(key, 9)}, {"TP1", DrainUri(key, 8)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_35", source);
    initial.front().emplace("dst_35", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_35";
    task.dst_location_id = "dst_35";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2)), LocationSpec("TP2", DrainUri(key, 3))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(EC_OK, results[0].ec);
    EXPECT_EQ(2u, results[0].rewritten_spec_count);
    std::vector<CacheLocationMap> maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    const CacheLocation &adopted = *maps[0].at("src_35");
    ASSERT_EQ(3u, adopted.SpecCount());
    EXPECT_EQ("TP0", adopted.SpecName(0));
    EXPECT_EQ("TP1", adopted.SpecName(1));
    EXPECT_EQ("TP2", adopted.SpecName(2));
    EXPECT_EQ(DrainUri(key, 1), adopted.SpecUriString(0));
    EXPECT_EQ(DrainUri(key, 8), adopted.SpecUriString(1));
    EXPECT_EQ(DrainUri(key, 9), adopted.SpecUriString(2));
    // tombstone 按任务给出的顺序持有旧地址。
    const CacheLocation &tombstone = *maps[0].at("dst_35");
    EXPECT_EQ(CLS_DELETING, tombstone.status());
    EXPECT_EQ(DrainUri(key, 2), tombstone.SpecUriString(0));
    EXPECT_EQ(DrainUri(key, 3), tombstone.SpecUriString(1));
}

// 两侧同名分片字节数不等：交换会破坏用量中性，拒绝。
TEST_F(MetaSearcherTest, TestAdoptReplicaRejectsSizeMismatch) {
    const KeyType key = 10036;
    const auto source =
        MakeDrainLocation("src_36", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    auto replica = std::make_shared<CacheLocation>(
        "dst_36",
        CLS_WRITING,
        DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
        1,
        std::vector<LocationSpec>{
            LocationSpec("TP1", "tair_mempool://pace_01/" + std::to_string(key) + "?size=2048&node_id=9")});
    replica->set_create_time(9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_36", source);
    initial.front().emplace("dst_36", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_36";
    task.dst_location_id = "dst_36";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    ASSERT_EQ(1u, results.size());
    EXPECT_NE(EC_OK, results[0].ec);
    std::vector<CacheLocationMap> maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    EXPECT_EQ(DrainUri(key, 2), maps[0].at("src_36")->SpecUriString(1));
    EXPECT_EQ(CLS_WRITING, maps[0].at("dst_36")->status());
}

TEST_F(MetaSearcherTest, TestAdoptReplicaRejectsShapeMismatch) {
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    EXPECT_EQ(EC_BADARGS,
              meta_searcher_->BatchAdoptReplicaSpecs(
                  request_context_.get(), {10037, 10038}, {MetaSearcher::AdoptReplicaTask{}}, results));
    ASSERT_EQ(2u, results.size());
    EXPECT_EQ(EC_BADARGS, results[0].ec);
    EXPECT_EQ(EC_BADARGS, results[1].ec);
}

// 转换前后读路径返回的 spec 名集合完全一致；退休之后仍由单个 location 覆盖整个 block。
TEST_F(MetaSearcherTest, TestAdoptReplicaKeepsReadCoverageAcrossTransition) {
    const KeyType key = 10039;
    const auto source = MakeDrainLocation(
        "src_39", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}, {"TP2", DrainUri(key, 3)}}, 4321);
    const auto replica = MakeDrainLocation("dst_39", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_39", source);
    initial.front().emplace("dst_39", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    CacheLocationVector before;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), {key}, before, &policy_));
    ASSERT_EQ(1u, before.size());
    const std::set<std::string> names_before = SpecNameSet(*before[0]);
    ASSERT_EQ((std::set<std::string>{"TP0", "TP1", "TP2"}), names_before);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_39";
    task.dst_location_id = "dst_39";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(EC_OK, results[0].ec);

    CacheLocationVector during;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), {key}, during, &policy_));
    ASSERT_EQ(1u, during.size());
    EXPECT_EQ(names_before, SpecNameSet(*during[0]));
    EXPECT_EQ(DrainUri(key, 9), during[0]->SpecUriString(1));

    std::vector<std::vector<ErrorCode>> cad_results;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchCADLocationStatus(
            request_context_.get(), {key}, {{MetaSearcher::LocationCADTask{"dst_39", CLS_DELETING}}}, cad_results));
    CacheLocationVector after;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), {key}, after, &policy_));
    ASSERT_EQ(1u, after.size());
    EXPECT_EQ(names_before, SpecNameSet(*after[0]));
    EXPECT_EQ(3u, after[0]->SpecCount());
    EXPECT_EQ(after[0]->spec_size(), after[0]->SpecCount());
    EXPECT_EQ(DrainUri(key, 9), after[0]->SpecUriString(1));
}

// prune 守卫：读路径提交 prune 时必须带上探测时的快照。源被就地交换后 id 与 create_time
// 都不变、只有 URI 变了，无期望值的 prune 会按 id 删掉已采纳新地址的整行。
TEST_F(MetaSearcherTest, TestPruneCarriesProbedSnapshotSoStalePruneCannotDeleteAdoptedSource) {
    const KeyType key = 10040;
    const std::string exited_uri = DrainUri(key, 2);
    const auto source = MakeDrainLocation(
        "src_40", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", exited_uri}, {"TP2", DrainUri(key, 3)}}, 4321);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_40", source);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);
    const std::string probed_value = source->ToJsonString();

    std::vector<std::vector<std::string>> pruned_loc_ids;
    std::vector<std::vector<std::string>> pruned_values;
    auto searcher = std::make_shared<MetaSearcher>(
        meta_indexer_,
        [](const CacheLocation &) { return true; },
        [&](const std::vector<int64_t> &,
            const std::vector<std::vector<std::string>> &loc_ids,
            const std::vector<std::vector<std::string>> &values,
            bool) {
            pruned_loc_ids.insert(pruned_loc_ids.end(), loc_ids.begin(), loc_ids.end());
            pruned_values.insert(pruned_values.end(), values.begin(), values.end());
        });

    auto probe_exited_node = [&exited_uri](const std::vector<const CacheLocation *> &locs) {
        MetaSearcher::StorageLocationExistResult res;
        for (const auto *loc : locs) {
            for (size_t i = 0; i < loc->SpecCount(); ++i) {
                if (loc->SpecUriString(i) == exited_uri) {
                    res.missing.insert(loc);
                    break;
                }
            }
        }
        return res;
    };

    // 交换之前探测：源引用已退出节点，被判缺失并提交 prune，期望值即探测时的快照。
    CacheLocationVector out;
    ASSERT_EQ(EC_OK,
              searcher->BatchGetBestLocation(request_context_.get(), {key}, out, &policy_, {}, {}, probe_exited_node));
    ASSERT_EQ(1u, pruned_loc_ids.size());
    EXPECT_EQ((std::vector<std::string>{"src_40"}), pruned_loc_ids[0]);
    ASSERT_EQ(1u, pruned_values.size());
    ASSERT_EQ(1u, pruned_values[0].size());
    EXPECT_EQ(probed_value, pruned_values[0][0]);

    // 交换落地：源改持新地址，id 与 create_time 不变。
    const auto replica = MakeDrainLocation("dst_40", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector added(1);
    added.front().emplace("src_40", source);
    added.front().emplace("dst_40", replica);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, added, properties).ec);
    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_40";
    task.dst_location_id = "dst_40";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", exited_uri)};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(EC_OK, results[0].ec);

    // 旧快照与当前记录不再一致：executor 的 MatchesDeleteExpectation 做 ToJsonString 精确
    // 比对，因此这条迟到的 prune 会被拒绝，已采纳新地址的行不会被删。
    std::vector<CacheLocationMap> maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    EXPECT_NE(probed_value, maps[0].at("src_40")->ToJsonString());
    EXPECT_EQ(DrainUri(key, 9), maps[0].at("src_40")->SpecUriString(1));

    // 交换之后重新探测：源只引用健康节点，不再被判缺失，也不再提交 prune。
    pruned_loc_ids.clear();
    pruned_values.clear();
    CacheLocationVector out2;
    ASSERT_EQ(EC_OK,
              searcher->BatchGetBestLocation(request_context_.get(), {key}, out2, &policy_, {}, {}, probe_exited_node));
    ASSERT_EQ(1u, out2.size());
    EXPECT_EQ((std::set<std::string>{"TP0", "TP1", "TP2"}), SpecNameSet(*out2[0]));
    EXPECT_TRUE(pruned_loc_ids.empty());
}

// 写已提交但回包丢失（EC_ERROR）：modifier_applied 与 adopted_specs/tombstone_bytes 必须
// 保留，调用方才能判别交换已落地并避免物理清理。若把它们清零，完成路径会误判「未生效」
// 并删掉持久源已引用的活 GA。
TEST_F(MetaSearcherTest, TestAdoptReplicaAmbiguousWritePreservesAppliedEvidence) {
    auto backend = ReplaceWithCommitThenFailUpsertBackend();
    ASSERT_NE(nullptr, backend);
    const KeyType key = 10041;
    const auto source =
        MakeDrainLocation("src_41", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    const auto replica = MakeDrainLocation("dst_41", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_41", source);
    initial.front().emplace("dst_41", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    backend->SetFailUpsert(true);
    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_41";
    task.dst_location_id = "dst_41";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    const auto ec = meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    EXPECT_NE(EC_OK, ec);
    ASSERT_EQ(1u, results.size());
    EXPECT_NE(EC_OK, results[0].ec);
    // 关键：落地证据不被清零，计数与幂等标记才归零。
    EXPECT_TRUE(results[0].modifier_applied);
    ASSERT_EQ(1u, results[0].adopted_specs.size());
    EXPECT_EQ(DrainUri(key, 9), results[0].adopted_specs[0].uri());
    EXPECT_EQ(1024u, results[0].tombstone_bytes);
    EXPECT_EQ(0u, results[0].rewritten_spec_count);
    EXPECT_FALSE(results[0].already_adopted);

    // 写其实已提交：视图里交换已落地，源持新地址、目标为持旧地址的 DELETING tombstone。
    backend->SetFailUpsert(false);
    std::vector<CacheLocationMap> maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    ASSERT_EQ(2u, maps[0].size());
    EXPECT_EQ(DrainUri(key, 9), maps[0].at("src_41")->SpecUriString(1));
    EXPECT_EQ(CLS_DELETING, maps[0].at("dst_41")->status());
    EXPECT_EQ(DrainUri(key, 2), maps[0].at("dst_41")->SpecUriString(0));
}

// 目标行不存在但源仍持旧地址：这不是「已退休」，而是目标从未建成或已被回滚。
// 必须失败，绝不能报 already_adopted 让一次从未发生的复制被记为成功。
TEST_F(MetaSearcherTest, TestAdoptReplicaAbsentTargetWithoutAdoptionIsNotSuccess) {
    const KeyType key = 10042;
    const auto source =
        MakeDrainLocation("src_42", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_42", source);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_42";
    task.dst_location_id = "dst_42"; // 不存在
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    const auto ec = meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    EXPECT_NE(EC_OK, ec);
    ASSERT_EQ(1u, results.size());
    EXPECT_NE(EC_OK, results[0].ec);
    EXPECT_FALSE(results[0].already_adopted);
    EXPECT_FALSE(results[0].modifier_applied);
    std::vector<CacheLocationMap> maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, maps));
    ASSERT_EQ(1u, maps[0].size());
    EXPECT_EQ(DrainUri(key, 2), maps[0].at("src_42")->SpecUriString(1));
}

// 目标行已退休且源确已持新地址：这才是合法的幂等重放，报 already_adopted 且不写。
TEST_F(MetaSearcherTest, TestAdoptReplicaAbsentTargetWithAdoptedSourceIsIdempotent) {
    const KeyType key = 10043;
    const auto source =
        MakeDrainLocation("src_43", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 9)}}, 4321);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_43", source);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_43";
    task.dst_location_id = "dst_43"; // 已退休
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_OK, results[0].ec);
    EXPECT_TRUE(results[0].already_adopted);
    EXPECT_FALSE(results[0].modifier_applied);
    EXPECT_EQ(0u, results[0].rewritten_spec_count);
    EXPECT_EQ(2u, results[0].source_spec_count);
    // 幂等路径也必须给出证据：调用方据此做权威读回证明，证据为空会被判为未解决。
    ASSERT_EQ(1u, results[0].adopted_specs.size());
    EXPECT_EQ("TP1", results[0].adopted_specs[0].name());
    EXPECT_EQ(DrainUri(key, 9), results[0].adopted_specs[0].uri());
}

// 收敛写入：跳过分类，按证据直接写出交换后的一对行。对未交换的一侧完成收敛，
// 对已交换的一侧幂等。分类式重放只能修「热落后」方向；「热超前」方向下分类判为
// DONE 而空操作，永远修不好另一侧，故收敛必须强制写入。
TEST_F(MetaSearcherTest, TestAdoptReplicaForceSwapConvergesBothDirections) {
    const KeyType key = 10044;
    const int64_t create_time = 4321;
    const auto source =
        MakeDrainLocation("src_44",
                          CLS_SERVING,
                          {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}, {"TP2", DrainUri(key, 3)}},
                          create_time);
    const auto replica = MakeDrainLocation("dst_44", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_44", source);
    initial.front().emplace("dst_44", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_44";
    task.dst_location_id = "dst_44";
    task.src_create_time = create_time;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    task.force_swap = true;
    task.replacement_specs = {LocationSpec("TP1", DrainUri(key, 9))};

    std::vector<MetaSearcher::AdoptReplicaResult> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results));
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_OK, results[0].ec);
    EXPECT_TRUE(results[0].modifier_applied);
    EXPECT_EQ(1u, results[0].rewritten_spec_count);
    ASSERT_EQ(1u, results[0].adopted_specs.size());
    EXPECT_EQ(DrainUri(key, 9), results[0].adopted_specs[0].uri());

    std::vector<CacheLocationMap> after;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, after));
    ASSERT_EQ(2u, after[0].size());
    const CacheLocation &adopted = *after[0].at("src_44");
    ASSERT_EQ(3u, adopted.SpecCount());
    EXPECT_EQ(create_time, adopted.create_time());
    EXPECT_EQ(CLS_SERVING, adopted.status());
    EXPECT_EQ(DrainUri(key, 1), adopted.SpecUriString(0));
    EXPECT_EQ(DrainUri(key, 9), adopted.SpecUriString(1));
    EXPECT_EQ(DrainUri(key, 3), adopted.SpecUriString(2));
    const CacheLocation &tombstone = *after[0].at("dst_44");
    EXPECT_EQ(CLS_DELETING, tombstone.status());
    ASSERT_EQ(1u, tombstone.SpecCount());
    EXPECT_EQ(DrainUri(key, 2), tombstone.SpecUriString(0));

    // 再写一次：已交换的一对行保持不变，收敛写入幂等。
    std::vector<MetaSearcher::AdoptReplicaResult> replay;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, replay));
    ASSERT_EQ(1u, replay.size());
    EXPECT_EQ(EC_OK, replay[0].ec);
    std::vector<CacheLocationMap> again;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, again));
    ASSERT_EQ(2u, again[0].size());
    EXPECT_EQ(adopted.ToJsonString(), again[0].at("src_44")->ToJsonString());
    EXPECT_EQ(tombstone.ToJsonString(), again[0].at("dst_44")->ToJsonString());
}

// 收敛写入的证据必须与 moved_specs 一一对应，且每个被搬名字都存在于源上。
// 证据缺失或名字对不上时拒绝整批，不得写出半个交换。
TEST_F(MetaSearcherTest, TestAdoptReplicaForceSwapRejectsMismatchedEvidence) {
    const KeyType key = 10045;
    const auto source =
        MakeDrainLocation("src_45", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    const auto replica = MakeDrainLocation("dst_45", CLS_WRITING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_45", source);
    initial.front().emplace("dst_45", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_45";
    task.dst_location_id = "dst_45";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    task.force_swap = true;

    // 证据为空。
    std::vector<MetaSearcher::AdoptReplicaResult> empty_evidence;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, empty_evidence);
    ASSERT_EQ(1u, empty_evidence.size());
    EXPECT_NE(EC_OK, empty_evidence[0].ec);

    // 证据名字不在源上。
    task.replacement_specs = {LocationSpec("TP7", DrainUri(key, 9))};
    std::vector<MetaSearcher::AdoptReplicaResult> foreign_name;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, foreign_name);
    ASSERT_EQ(1u, foreign_name.size());
    EXPECT_NE(EC_OK, foreign_name[0].ec);

    std::vector<CacheLocationMap> after;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, after));
    ASSERT_EQ(2u, after[0].size());
    EXPECT_EQ(DrainUri(key, 2), after[0].at("src_45")->SpecUriString(1));
    EXPECT_EQ(CLS_WRITING, after[0].at("dst_45")->status());
}

// 状态必须与分类一并锁定。入口放宽到 WRITING||DELETING 只是为了让 DONE 重放能过；
// 并发 trim 或整 key 删除会把仍持新地址的目标翻成 DELETING。若分类不锁状态，这种目标
// 会被判为 PENDING 而采纳进源，而那条删除流水线随后会物理释放源刚引用的新地址。
TEST_F(MetaSearcherTest, TestAdoptReplicaRejectsDeletingTargetStillHoldingNewAddresses) {
    const KeyType key = 10046;
    const auto source =
        MakeDrainLocation("src_46", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    // 目标已被他人翻成 DELETING，但仍持有新地址（尚未物理删除）。
    const auto claimed = MakeDrainLocation("dst_46", CLS_DELETING, {{"TP1", DrainUri(key, 9)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_46", source);
    initial.front().emplace("dst_46", claimed);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_46";
    task.dst_location_id = "dst_46";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};

    std::vector<MetaSearcher::AdoptReplicaResult> classified;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, classified);
    ASSERT_EQ(1u, classified.size());
    EXPECT_EQ(EC_MISMATCH, classified[0].ec);
    EXPECT_FALSE(classified[0].modifier_applied);

    // 收敛写入同样不得从被他人改写的目标采纳。
    task.force_swap = true;
    task.replacement_specs = {LocationSpec("TP1", DrainUri(key, 9))};
    std::vector<MetaSearcher::AdoptReplicaResult> forced;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, forced);
    ASSERT_EQ(1u, forced.size());
    EXPECT_EQ(EC_MISMATCH, forced[0].ec);
    EXPECT_FALSE(forced[0].modifier_applied);

    std::vector<CacheLocationMap> after;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, after));
    ASSERT_EQ(2u, after[0].size());
    EXPECT_EQ(DrainUri(key, 2), after[0].at("src_46")->SpecUriString(1));
    EXPECT_EQ(DrainUri(key, 9), after[0].at("dst_46")->SpecUriString(0));
}

// 收敛写入也不得把已被合法写入更新到第三个地址的源覆盖回证据里的地址。
TEST_F(MetaSearcherTest, TestAdoptReplicaForceSwapRejectsSourceAdvancedPastEvidence) {
    const KeyType key = 10047;
    const auto source =
        MakeDrainLocation("src_47", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 7)}}, 4321);
    const auto tombstone = MakeDrainLocation("dst_47", CLS_DELETING, {{"TP1", DrainUri(key, 2)}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_47", source);
    initial.front().emplace("dst_47", tombstone);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_47";
    task.dst_location_id = "dst_47";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    task.force_swap = true;
    task.replacement_specs = {LocationSpec("TP1", DrainUri(key, 9))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_MISMATCH, results[0].ec);

    std::vector<CacheLocationMap> after;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, after));
    EXPECT_EQ(DrainUri(key, 7), after[0].at("src_47")->SpecUriString(1));
}

// 目标缺失分支必须校验被搬名字确实存在于源上。名字整体缺失时无从证明它被搬过，
// 而且源此时不覆盖整个 block；按已采纳报成功会释放去重标记并留下缺分片的 block。
TEST_F(MetaSearcherTest, TestAdoptReplicaAbsentTargetRequiresMovedNameOnSource) {
    const KeyType key = 10048;
    // 源只有 TP0：被搬名字 TP1 根本不在源上。
    const auto source = MakeDrainLocation("src_48", CLS_SERVING, {{"TP0", DrainUri(key, 1)}}, 4321);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_48", source);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_48";
    task.dst_location_id = "dst_48"; // 从不存在
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_NOENT, results[0].ec);
    EXPECT_FALSE(results[0].already_adopted);
    EXPECT_TRUE(results[0].adopted_specs.empty());
    std::vector<CacheLocationMap> after;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, after));
    ASSERT_EQ(1u, after.size());
    EXPECT_EQ(1u, after[0].size());
}

// 收敛写入必须自行校验用量中性：它原样沿用两侧的 validated 总量，不能依赖证据
// 曾经通过过普通 PENDING 路径的字节数校验。
TEST_F(MetaSearcherTest, TestAdoptReplicaForceSwapRejectsSizeMismatch) {
    const KeyType key = 10049;
    const auto source =
        MakeDrainLocation("src_49", CLS_SERVING, {{"TP0", DrainUri(key, 1)}, {"TP1", DrainUri(key, 2)}}, 4321);
    const std::string bigger = "tair_mempool://pace_01/" + std::to_string(key) + "?size=2048&node_id=9";
    const auto replica = MakeDrainLocation("dst_49", CLS_WRITING, {{"TP1", bigger}}, 9999);
    CacheLocationMapVector initial(1);
    initial.front().emplace("src_49", source);
    initial.front().emplace("dst_49", replica);
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {key}, initial, properties).ec);

    MetaSearcher::AdoptReplicaTask task;
    task.src_location_id = "src_49";
    task.dst_location_id = "dst_49";
    task.src_create_time = 4321;
    task.moved_specs = {LocationSpec("TP1", DrainUri(key, 2))};
    task.force_swap = true;
    task.replacement_specs = {LocationSpec("TP1", bigger)};
    std::vector<MetaSearcher::AdoptReplicaResult> results;
    meta_searcher_->BatchAdoptReplicaSpecs(request_context_.get(), {key}, {task}, results);
    ASSERT_EQ(1u, results.size());
    EXPECT_EQ(EC_MISMATCH, results[0].ec);
    EXPECT_FALSE(results[0].modifier_applied);

    std::vector<CacheLocationMap> after;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, after));
    ASSERT_EQ(2u, after[0].size());
    EXPECT_EQ(DrainUri(key, 2), after[0].at("src_49")->SpecUriString(1));
    EXPECT_EQ(CLS_WRITING, after[0].at("dst_49")->status());
}

TEST_F(MetaSearcherTest, TestBatchDeleteFinalLocationsReclaimsDuplicateKeyOnce) {
    constexpr KeyType reclaimed_key = 10014;
    constexpr KeyType retained_key = 10015;
    const std::string location_a = "event_report#mem#127.0.0.14:8080";
    const std::string location_b = "event_report#disk#127.0.0.14:8080";
    const std::string retained_location = "event_report#mem#127.0.0.15:8080";

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks = {
        {{location_a,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("tp0", "event_report://127.0.0.14:8080/mem")}},
         {location_b,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("tp1", "event_report://127.0.0.14:8080/disk")}}},
        {{retained_location,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("tp0", "event_report://127.0.0.15:8080/mem")}}},
    };
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(
                  request_context_.get(), {reclaimed_key, retained_key}, merge_tasks, per_key_ec));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), per_key_ec);
    ASSERT_EQ(2u, meta_indexer_->GetKeyCount());

    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> delete_tasks = {{
        {location_a, {"tp0"}},
        {location_b, {"tp1"}},
    }};
    std::vector<std::vector<ErrorCode>> delete_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocationSpecs(
                  request_context_.get(), {reclaimed_key}, delete_tasks, delete_results));
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK, EC_OK}}), delete_results);
    EXPECT_EQ(1u, meta_indexer_->GetKeyCount());

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchGetLocation(request_context_.get(), {reclaimed_key, retained_key}, mask, location_maps));
    ASSERT_EQ(2u, location_maps.size());
    EXPECT_TRUE(location_maps[0].empty());
    EXPECT_EQ(1u, location_maps[1].count(retained_location));
}

TEST_F(MetaSearcherTest, TestBatchDeleteLocationSpecsValidatesShapeAndMissingLocationIsIdempotent) {
    MetaSearcher::KeyVector keys = {10004};
    const std::string existing_location_id = "event_report#mem#127.0.0.1:8080";

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks = {{
        {existing_location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));

    std::vector<std::vector<ErrorCode>> delete_results;
    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> mismatched_tasks;
    EXPECT_EQ(EC_BADARGS,
              meta_searcher_->BatchDeleteLocationSpecs(request_context_.get(), keys, mismatched_tasks, delete_results));
    EXPECT_TRUE(delete_results.empty());

    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> missing_location_tasks = {{
        {"event_report#mem#127.0.0.2:8080", {"linear_0"}},
    }};
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchDeleteLocationSpecs(request_context_.get(), keys, missing_location_tasks, delete_results));
    ASSERT_EQ(1u, delete_results.size());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), delete_results[0]);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    auto existing = location_maps[0].find(existing_location_id);
    ASSERT_NE(location_maps[0].end(), existing);
    ASSERT_TRUE(existing->second);
    ASSERT_EQ(1u, existing->second->SpecCount());
    EXPECT_EQ("linear_0", existing->second->SpecName(0));
}

TEST_F(MetaSearcherTest, TestBatchSpecMutationsRejectDuplicateRmwTargetsBeforeWriting) {
    const int64_t key = 10013;
    const std::string location_id = "kvs#event_report_l2#mem#duplicate-target:8080";
    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> seed = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("tp0", "event_report://duplicate-target:8080/mem?source=seed_tp0"),
          LocationSpec("tp1", "event_report://duplicate-target:8080/mem?source=seed_tp1")}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, seed, per_key_ec));

    auto duplicate_merge = seed;
    duplicate_merge[0].push_back({location_id,
                                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                                  CacheLocationStatus::CLS_SERVING,
                                  {LocationSpec("tp2", "event_report://duplicate-target:8080/mem?source=lost")}});
    EXPECT_EQ(EC_BADARGS,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, duplicate_merge, per_key_ec));
    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS}), per_key_ec);

    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> duplicate_delete = {{
        {location_id, {"tp0"}},
        {location_id, {"tp1"}},
    }};
    std::vector<std::vector<ErrorCode>> delete_results;
    EXPECT_EQ(
        EC_BADARGS,
        meta_searcher_->BatchDeleteLocationSpecs(request_context_.get(), {key}, duplicate_delete, delete_results));
    ASSERT_EQ(1u, delete_results.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS, EC_BADARGS}), delete_results[0]);

    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> empty_delete = {{
        {"kvs#event_report_l2#mem#missing:8080", {}},
    }};
    EXPECT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocationSpecs(request_context_.get(), {key}, empty_delete, delete_results));
    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS}), delete_results[0]);

    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> duplicate_key_replace = {
        {{location_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("tp0", "event_report://duplicate-target:8080/mem?source=replace_a")}}},
        {{location_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("tp0", "event_report://duplicate-target:8080/mem?source=replace_b")}}},
    };
    EXPECT_EQ(EC_BADARGS,
              meta_searcher_->BatchReplaceLocationSpecs(
                  request_context_.get(), {key, key}, duplicate_key_replace, per_key_ec));
    EXPECT_EQ((std::vector<ErrorCode>{EC_BADARGS, EC_BADARGS}), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    const CacheLocation &stored = *location_maps[0].at(location_id);
    ASSERT_EQ(2u, stored.SpecCount());
    EXPECT_EQ(std::string::npos, stored.SpecUriString(0).find("source=lost"));
    EXPECT_EQ(std::string::npos, stored.SpecUriString(1).find("source=lost"));
}

TEST_F(MetaSearcherTest, TestBatchDeleteLocationSpecsIsIdempotentForMissingData) {
    const MetaSearcher::KeyVector keys = {10008};
    const std::string location_id = "kvs#event_report_l2#mem#127.0.0.1:8080";
    std::vector<ErrorCode> per_key_ec;
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks = {{
        {location_id,
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CacheLocationStatus::CLS_SERVING,
         {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem")}},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));

    std::vector<std::vector<ErrorCode>> delete_results;
    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> delete_tasks = {{
        {location_id, {"missing_spec"}},
    }};
    std::vector<std::vector<bool>> missing_targets;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocationSpecs(
                  request_context_.get(), keys, delete_tasks, delete_results, &missing_targets));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), delete_results[0]);
    ASSERT_EQ(1u, missing_targets.size());
    ASSERT_EQ((std::vector<bool>{false}), missing_targets[0]);

    delete_tasks = {{{"kvs#event_report_l2#disk#127.0.0.1:8080", {"linear_0"}}}};
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocationSpecs(
                  request_context_.get(), keys, delete_tasks, delete_results, &missing_targets));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), delete_results[0]);
    ASSERT_EQ((std::vector<bool>{true}), missing_targets[0]);

    const MetaSearcher::KeyVector absent_keys = {10080};
    delete_tasks = {{{location_id, {"linear_0"}}}};
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocationSpecs(
                  request_context_.get(), absent_keys, delete_tasks, delete_results, &missing_targets));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), delete_results[0]);
    ASSERT_EQ((std::vector<bool>{true}), missing_targets[0]);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].size());
    const CacheLocation &stored = *location_maps[0].at(location_id);
    ASSERT_EQ(1u, stored.SpecCount());
    EXPECT_EQ("linear_0", stored.SpecName(0));
}

TEST_F(MetaSearcherTest, TestBatchMutationWriteLeaseIsAcquiredOncePerRmwPhase) {
    const MetaSearcher::KeyVector keys = {10081, 10082, 10083};
    const std::string location_id = "kvs#event_report_l2#mem#lease-host:8080";
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        merge_tasks.push_back({{
            location_id,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("tp0", "event_report://lease-host:8080/mem?size=1")},
        }});
    }
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec));

    size_t acquire_count = 0;
    MetaSearcher::AcquireMetadataWriteLeaseFunc acquire_write_lease = [&] {
        ++acquire_count;
        return std::make_pair(EC_OK, std::static_pointer_cast<void>(std::make_shared<size_t>(acquire_count)));
    };

    // Every key already has this location. The fused targeted RMW holds one
    // lease from the post-read fence check through the single upsert phase.
    for (auto &tasks : merge_tasks) {
        tasks[0].specs = {LocationSpec("tp1", "event_report://lease-host:8080/mem?size=2")};
    }
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(
                  request_context_.get(), keys, merge_tasks, per_key_ec, acquire_write_lease));
    EXPECT_EQ(1u, acquire_count);
    EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK), per_key_ec);

    acquire_count = 0;
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        replace_tasks.push_back({{
            location_id,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("tp2", "event_report://lease-host:8080/mem?size=3")},
        }});
    }
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(
                  request_context_.get(), keys, replace_tasks, per_key_ec, acquire_write_lease));
    EXPECT_EQ(1u, acquire_count);
    EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK), per_key_ec);

    acquire_count = 0;
    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> delete_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        delete_tasks.push_back({{location_id, {"tp2"}}});
    }
    std::vector<std::vector<ErrorCode>> delete_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocationSpecs(
                  request_context_.get(), keys, delete_tasks, delete_results, nullptr, acquire_write_lease));
    EXPECT_EQ(1u, acquire_count);
    ASSERT_EQ(keys.size(), delete_results.size());
    for (const auto &results : delete_results) {
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), results);
    }
}

TEST_F(MetaSearcherTest, TestBatchMutationWriteLeaseFailurePreventsAllWrites) {
    const MetaSearcher::KeyVector keys = {10084, 10085};
    const std::string location_id = "kvs#event_report_l2#mem#fenced-host:8080";
    size_t acquire_count = 0;
    MetaSearcher::AcquireMetadataWriteLeaseFunc reject_write = [&] {
        ++acquire_count;
        return std::make_pair(EC_NODE_NOT_REGISTERED, MetaSearcher::MetadataWriteLease{});
    };

    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        merge_tasks.push_back({{
            location_id,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("tp0", "event_report://fenced-host:8080/mem")},
        }});
    }
    std::vector<ErrorCode> per_key_ec;
    EXPECT_EQ(
        EC_ERROR,
        meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, merge_tasks, per_key_ec, reject_write));
    EXPECT_EQ(1u, acquire_count);
    EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_NODE_NOT_REGISTERED), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(keys.size(), location_maps.size());
    EXPECT_TRUE(std::all_of(
        location_maps.begin(), location_maps.end(), [](const auto &locations) { return locations.empty(); }));

    acquire_count = 0;
    std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> replace_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        replace_tasks.push_back({{
            location_id,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("tp1", "event_report://fenced-host:8080/mem")},
        }});
    }
    EXPECT_NE(EC_OK,
              meta_searcher_->BatchReplaceLocationSpecs(
                  request_context_.get(), keys, replace_tasks, per_key_ec, reject_write));
    EXPECT_EQ(1u, acquire_count);
    EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_NODE_NOT_REGISTERED), per_key_ec);

    acquire_count = 0;
    std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> delete_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        delete_tasks.push_back({{location_id, {"tp0"}}});
    }
    std::vector<std::vector<ErrorCode>> delete_results;
    std::vector<std::vector<bool>> missing_targets;
    EXPECT_NE(EC_OK,
              meta_searcher_->BatchDeleteLocationSpecs(
                  request_context_.get(), keys, delete_tasks, delete_results, &missing_targets, reject_write));
    EXPECT_EQ(1u, acquire_count);
    ASSERT_EQ(keys.size(), delete_results.size());
    ASSERT_EQ(keys.size(), missing_targets.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        EXPECT_EQ((std::vector<ErrorCode>{EC_NODE_NOT_REGISTERED}), delete_results[i]);
        EXPECT_EQ((std::vector<bool>{false}), missing_targets[i]);
    }
}

TEST_F(MetaSearcherTest, TestBatchMergeDoesNotReacquireLeaseInsideFusedRmw) {
    const MetaSearcher::KeyVector keys = {10086, 10087};
    const std::string location_id = "kvs#event_report_l2#mem#lease-race:8080";
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        tasks.push_back({{
            location_id,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            CacheLocationStatus::CLS_SERVING,
            {LocationSpec("tp0", "event_report://lease-race:8080/mem?phase=seed")},
        }});
    }
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));

    for (auto &per_key_tasks : tasks) {
        per_key_tasks[0].specs = {LocationSpec("tp1", "event_report://lease-race:8080/mem?phase=stale")};
    }
    size_t acquire_count = 0;
    MetaSearcher::AcquireMetadataWriteLeaseFunc fail_if_reacquired = [&] {
        ++acquire_count;
        if (acquire_count == 1) {
            return std::make_pair(EC_OK, std::static_pointer_cast<void>(std::make_shared<size_t>(acquire_count)));
        }
        return std::make_pair(EC_NODE_NOT_REGISTERED, MetaSearcher::MetadataWriteLease{});
    };
    EXPECT_EQ(
        EC_OK,
        meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec, fail_if_reacquired));
    EXPECT_EQ(1u, acquire_count);
    EXPECT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK), per_key_ec);

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, location_maps));
    ASSERT_EQ(keys.size(), location_maps.size());
    for (const auto &locations : location_maps) {
        ASSERT_EQ(1u, locations.size());
        const CacheLocation &stored = *locations.at(location_id);
        ASSERT_EQ(2u, stored.SpecCount());
        EXPECT_EQ("tp0", stored.SpecName(0));
        EXPECT_EQ("tp1", stored.SpecName(1));
        EXPECT_NE(std::string::npos, stored.SpecUriString(1).find("phase=stale"));
    }
}

TEST_F(MetaSearcherTest, TestCleanupLocationsByPredicateSubmitsExactObservedValue) {
    const MetaSearcher::KeyVector keys = {10009, 10010};
    const std::string stale_id = "kvs#event_report_l2#mem#127.0.0.1:8080";
    const std::string current_id = "kvs#event_report_l2#mem#127.0.0.2:8080";
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {
        {{stale_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("linear_0", "event_report://127.0.0.1:8080/mem")}}},
        {{current_id,
          DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
          CacheLocationStatus::CLS_SERVING,
          {LocationSpec("linear_0", "event_report://127.0.0.2:8080/mem")}}},
    };
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, per_key_ec));

    std::vector<CacheLocationMap> observed_locations;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, observed_locations));
    ASSERT_EQ(2u, observed_locations.size());
    const std::string expected_stale_value = observed_locations[0].at(stale_id)->ToJsonString();

    std::vector<std::tuple<int64_t, std::string, std::string>> submitted;
    bool submitted_metadata_only = false;
    SubmitDelReqFunc capture = [&submitted,
                                &submitted_metadata_only](const std::vector<int64_t> &submitted_keys,
                                                          const std::vector<std::vector<std::string>> &location_ids,
                                                          const std::vector<std::vector<std::string>> &expected_values,
                                                          bool metadata_only) {
        submitted_metadata_only = metadata_only;
        for (size_t i = 0; i < submitted_keys.size(); ++i) {
            for (size_t j = 0; j < location_ids[i].size(); ++j) {
                submitted.emplace_back(submitted_keys[i], location_ids[i][j], expected_values[i][j]);
            }
        }
    };
    MetaSearcher cleanup_searcher(meta_indexer_, dummy_check_loc_data_exist, std::move(capture));
    ASSERT_EQ(EC_OK,
              cleanup_searcher.CleanupLocationsByPredicate(
                  request_context_.get(),
                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                  1,
                  [&stale_id](int64_t, const std::string &location_id, const CacheLocation &) {
                      return location_id == stale_id;
                  }));

    ASSERT_EQ(1u, submitted.size());
    EXPECT_EQ(10009, std::get<0>(submitted[0]));
    EXPECT_EQ(stale_id, std::get<1>(submitted[0]));
    EXPECT_EQ(expected_stale_value, std::get<2>(submitted[0]));
    EXPECT_TRUE(submitted_metadata_only);

    bool predicate_called = false;
    ASSERT_EQ(EC_OK,
              cleanup_searcher.CleanupLocationsByPredicate(
                  request_context_.get(),
                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                  1,
                  [&predicate_called](int64_t, const std::string &, const CacheLocation &) {
                      predicate_called = true;
                      return true;
                  },
                  [] { return true; }));
    EXPECT_FALSE(predicate_called);
    EXPECT_EQ(1u, submitted.size());

    bool epoch_changed = false;
    size_t visited_location_count = 0;
    const size_t submitted_before_early_abort = submitted.size();
    ASSERT_EQ(EC_OK,
              cleanup_searcher.CleanupLocationsByPredicate(
                  request_context_.get(),
                  DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                  1,
                  [&epoch_changed, &visited_location_count](int64_t, const std::string &, const CacheLocation &) {
                      ++visited_location_count;
                      epoch_changed = true;
                      return true;
                  },
                  [&epoch_changed] { return epoch_changed; }));
    // The epoch changes while processing batch 1. Cancellation is observed at
    // the next batch boundary, while the per-location predicate remains the
    // final guard for every location already scanned in batch 1.
    EXPECT_EQ(1u, visited_location_count);
    EXPECT_EQ(submitted_before_early_abort + 1, submitted.size());
}

TEST_F(MetaSearcherTest, TestPrefixMatch) {
    // 首先添加一些测试数据
    MetaSearcher::KeyVector keys = {10, 20, 30};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs);

    CacheLocationVector locations = {location1, location2, location3};
    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    {
        // 改成serving之前match不到
        CacheLocationVector out_locations;
        BlockMask mask; // 空mask，不跳过任何元素

        ec = meta_searcher_->PrefixMatch(request_context_.get(), keys, mask, out_locations, &policy_);
        EXPECT_EQ(ec, ErrorCode::EC_OK);
        EXPECT_EQ(out_locations.size(), 0);
    }

    std::vector<CacheLocationStatus> new_status(out_location_ids.size(), CacheLocationStatus::CLS_SERVING);
    // 构建批量任务，每个key对应一个任务
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> batch_tasks;
    batch_tasks.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_location_ids[i], new_status[i]});
        batch_tasks.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);

    struct PrefixMatchTestData {
        MetaSearcher::KeyVector keys;
        size_t result_length;
    };
    std::vector<PrefixMatchTestData> test_datas;
    test_datas.push_back({{10, 20, 30}, 3});
    test_datas.push_back({{10, 20, 999}, 2});
    test_datas.push_back({{10, 999, 999}, 1});
    test_datas.push_back({{999, 999, 999}, 0});
    test_datas.push_back({{}, 0});
    test_datas.push_back({{10}, 1});
    test_datas.push_back({{10, 20}, 2});
    test_datas.push_back({{10, 999, 30}, 1});

    for (auto &test_data : test_datas) {

        // 测试PrefixMatch
        CacheLocationVector out_locations;
        BlockMask mask; // 空mask，不跳过任何元素

        ec = meta_searcher_->PrefixMatch(request_context_.get(), test_data.keys, mask, out_locations, &policy_);

        // 验证结果
        EXPECT_EQ(ec, ErrorCode::EC_OK);
        EXPECT_EQ(out_locations.size(), test_data.result_length);

        // 验证返回的 locations（合并视图的 id 无单一元数据语义；type 为策略 winner 的后端类型）
        for (size_t i = 0; i < out_locations.size(); i++) {
            EXPECT_EQ(out_locations[i]->status(), CLS_SERVING);
        }
    }

    // 测试带mask的PrefixMatch
    std::vector<BlockMask> mask_vectors;
    mask_vectors.emplace_back(BlockMaskVector{true, false, false}); // 跳过第一个元素
    mask_vectors.emplace_back(BlockMaskOffset{1});                  // 跳过第一个元素

    for (auto &block_mask : mask_vectors) {
        CacheLocationVector out_locations;
        out_locations.clear();
        ec = meta_searcher_->PrefixMatch(request_context_.get(), keys, block_mask, out_locations, &policy_);

        // 验证结果 - 应该只返回后两个元素
        EXPECT_EQ(ec, ErrorCode::EC_OK);
        EXPECT_EQ(out_locations.size(), 2);

        // 验证返回的 locations（合并视图的 id 无单一元数据语义）
        for (size_t i = 0; i < out_locations.size(); i++) {
            EXPECT_EQ(out_locations[i]->status(), CLS_SERVING);
        }
    }
}

TEST_F(MetaSearcherTest, TestBatchGet) {
    // 首先添加一些测试数据
    MetaSearcher::KeyVector keys = {100, 200, 300};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs);

    CacheLocationVector locations = {location1, location2, location3};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 测试BatchGetLocation
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);

    // 验证结果
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    // 验证返回的location maps
    for (size_t i = 0; i < out_location_maps.size(); i++) {
        const auto &location_map = out_location_maps[i];
        EXPECT_FALSE(location_map.empty());
        EXPECT_EQ(location_map.size(), 1);

        // 验证location信息
        auto it = location_map.find(out_location_ids[i]);
        EXPECT_NE(it, location_map.end());

        if (it != location_map.end()) {
            const auto &location = *it->second;
            EXPECT_EQ(location.id(), out_location_ids[i]);
            EXPECT_EQ(location.status(), CLS_WRITING);
            EXPECT_EQ(location.type(), locations[i]->type());
        }
    }

    // 测试带mask的PrefixMatch
    std::vector<BlockMask> mask_vectors;
    mask_vectors.emplace_back(BlockMaskVector{false, true, true}); // 跳过后二个元素
    mask_vectors.emplace_back(BlockMaskOffset{2});                 // 跳过前两个元素

    for (auto &block_mask : mask_vectors) {
        out_location_maps.clear();
        ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, block_mask, out_location_maps);

        // 验证结果 - 应该返回1个元素
        EXPECT_EQ(ec, ErrorCode::EC_OK);
        EXPECT_EQ(out_location_maps.size(), 1);

        // 应该有数据
        for (size_t idx = 0; idx < 1; idx++) {
            EXPECT_FALSE(out_location_maps[idx].empty());
            EXPECT_EQ(out_location_maps[idx].size(), 1);
        }
    }
}

TEST_F(MetaSearcherTest, TestBatchUpdateLocationStatus) {
    // 首先添加一些测试数据
    MetaSearcher::KeyVector keys = {1000, 2000, 3000};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs);

    CacheLocationVector locations = {location1, location2, location3};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 验证初始状态为CLS_WRITING
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (size_t i = 0; i < out_location_maps.size(); i++) {
        const auto &location_map = out_location_maps[i];
        EXPECT_FALSE(location_map.empty());
        EXPECT_EQ(location_map.size(), 1);

        // 验证location信息
        auto it = location_map.find(out_location_ids[i]);
        EXPECT_NE(it, location_map.end());

        if (it != location_map.end()) {
            const auto &location = *it->second;
            EXPECT_EQ(location.id(), out_location_ids[i]);
            EXPECT_EQ(location.status(), CLS_WRITING); // 初始状态应为CLS_WRITING
            EXPECT_EQ(location.type(), locations[i]->type());
        }
    }

    // 准备更新状态的数据
    std::vector<CacheLocationStatus> new_statuses = {CLS_SERVING, CLS_DELETING, CLS_NEW};

    // 构建批量任务，每个key对应一个任务
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> batch_tasks;
    batch_tasks.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_location_ids[i], new_statuses[i]});
        batch_tasks.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);

    // 验证状态已更新
    out_location_maps.clear();
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (size_t i = 0; i < out_location_maps.size(); i++) {
        const auto &location_map = out_location_maps[i];
        EXPECT_FALSE(location_map.empty());
        EXPECT_EQ(location_map.size(), 1);

        // 验证location信息
        auto it = location_map.find(out_location_ids[i]);
        EXPECT_NE(it, location_map.end());

        if (it != location_map.end()) {
            const auto &location = *it->second;
            EXPECT_EQ(location.id(), out_location_ids[i]);
            EXPECT_EQ(location.status(), new_statuses[i]); // 状态应已更新
            EXPECT_EQ(location.type(), locations[i]->type());
        }
    }

    // 测试错误情况：key、location_id和status数量不匹配
    std::vector<std::string> mismatched_location_ids = {out_location_ids[0], out_location_ids[1]}; // 只有两个
    std::vector<CacheLocationStatus> mismatched_statuses = {CLS_SERVING, CLS_DELETING, CLS_NEW, CLS_WRITING}; // 四个

    // 测试错误情况：keys和batch_tasks大小不匹配
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> mismatched_batch_tasks;
    // 只为前两个keys创建任务，但keys有三个，应该返回EC_BADARGS
    for (size_t i = 0; i < 2; ++i) { // 只为前两个key创建任务
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_location_ids[i], new_statuses[i]});
        mismatched_batch_tasks.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> out_batch_results1;
    ec = meta_searcher_->BatchUpdateLocationStatus(
        request_context_.get(), keys, mismatched_batch_tasks, out_batch_results1);
    EXPECT_EQ(ec, ErrorCode::EC_BADARGS);

    // 为三个keys创建任务，但keys只有两个，应该返回EC_BADARGS
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> mismatched_batch_tasks2;
    for (size_t i = 0; i < 3; ++i) { // 为三个key创建任务
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_location_ids[i], new_statuses[i]});
        mismatched_batch_tasks2.push_back(tasks);
    }

    std::vector<MetaSearcher::KeyVector::value_type> mismatched_keys = {keys[0], keys[1]}; // 只有两个key
    std::vector<std::vector<ErrorCode>> out_batch_results2;
    ec = meta_searcher_->BatchUpdateLocationStatus(
        request_context_.get(), mismatched_keys, mismatched_batch_tasks2, out_batch_results2);
    EXPECT_EQ(ec, ErrorCode::EC_BADARGS);
}

// LocationUpdateTask 的 checksum 必须落到对应 LocationSpec，而不是整个 CacheLocation。
TEST_F(MetaSearcherTest, TestBatchUpdateLocationStatusPersistsPerSpecChecksum) {
    MetaSearcher::KeyVector keys = {7001, 7002};
    const std::vector<LocationSpec> location_specs{{"tp0", "file://a"}, {"tp1", "file://b"}};
    CacheLocationVector locations = {
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 2, location_specs),
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 2, location_specs),
    };
    std::vector<std::string> out_location_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids));
    ASSERT_EQ(out_location_ids.size(), keys.size());

    const std::string kChecksumA = "0x1234567890ABCDEF";
    const std::string kChecksumB = "-42";
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> batch_tasks{
        {{out_location_ids[0], CLS_SERVING, {{"tp1", kChecksumB}, {"tp0", kChecksumA}}}},
        {{out_location_ids[1], CLS_SERVING, {{"tp0", kChecksumB}}}},
    };
    std::vector<std::vector<ErrorCode>> out_batch_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results));

    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps));
    ASSERT_EQ(out_location_maps.size(), 2u);
    const CacheLocation &first_location = *out_location_maps[0].at(out_location_ids[0]);
    const CacheLocation &second_location = *out_location_maps[1].at(out_location_ids[1]);
    ASSERT_EQ(2u, first_location.SpecCount());
    ASSERT_EQ(2u, second_location.SpecCount());
    EXPECT_EQ(first_location.SpecChecksum(0), kChecksumA);
    EXPECT_EQ(first_location.SpecChecksum(1), kChecksumB);
    EXPECT_EQ(second_location.SpecChecksum(0), kChecksumB);
    EXPECT_FALSE(second_location.HasSpecChecksum(1));
    EXPECT_TRUE(first_location.HasSpecChecksum(0));
    EXPECT_TRUE(second_location.HasSpecChecksum(0));
}

TEST_F(MetaSearcherTest, TestBatchUpdateLocationStatusWithoutChecksumPreservesExisting) {
    MetaSearcher::KeyVector keys = {7100};
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    location_specs[0].set_name("tp0");
    CacheLocationVector locations = {
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs),
    };
    std::vector<std::string> out_location_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids));
    // Make the initial add visible before exercising the two update RMWs below.
    ASSERT_TRUE(meta_indexer_->Sync(keys));

    // 先写入一个 checksum
    const std::string kInitial = "0xDEADBEEF";
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> first_tasks{
        {MetaSearcher::LocationUpdateTask{out_location_ids[0], CLS_SERVING, {{"tp0", kInitial}}}},
    };
    std::vector<std::vector<ErrorCode>> first_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, first_tasks, first_results));
    // The test backend queues writes asynchronously. Drain the first update so
    // the second RMW reads the checksum-bearing value whose preservation is
    // under test.
    ASSERT_TRUE(meta_indexer_->Sync(keys));

    // 再用 has_checksum=false 调用，原 checksum 应保留。
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> second_tasks{
        {MetaSearcher::LocationUpdateTask{out_location_ids[0], CLS_SERVING}},
    };
    std::vector<std::vector<ErrorCode>> second_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, second_tasks, second_results));

    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps));
    const CacheLocation &stored = *out_location_maps[0].at(out_location_ids[0]);
    EXPECT_EQ(stored.SpecChecksum(0), kInitial);
    EXPECT_TRUE(stored.HasSpecChecksum(0));

    // Empty batch placeholders are omitted updates, even for existing values.
    ASSERT_TRUE(meta_indexer_->Sync(keys));
    second_tasks[0][0].spec_checksums = {{"tp0", ""}};
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, second_tasks, second_results));
    ASSERT_TRUE(meta_indexer_->Sync(keys));
    out_location_maps.clear();
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps));
    const CacheLocation &after_empty = *out_location_maps[0].at(out_location_ids[0]);
    EXPECT_TRUE(after_empty.HasSpecChecksum(0));
    EXPECT_EQ(kInitial, after_empty.SpecChecksum(0));
}

TEST_F(MetaSearcherTest, TestBatchUpdateLocationStatusPersistsZeroChecksum) {
    MetaSearcher::KeyVector keys = {7101};
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    location_specs[0].set_name("tp0");
    CacheLocationVector locations = {
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs),
    };
    std::vector<std::string> out_location_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids));

    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks{
        {MetaSearcher::LocationUpdateTask{out_location_ids[0], CLS_SERVING, {{"tp0", "0"}}}},
    };
    std::vector<std::vector<ErrorCode>> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, tasks, results));

    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps));
    const auto &location = out_location_maps[0].at(out_location_ids[0]);
    ASSERT_EQ(location->SpecCount(), 1u);
    EXPECT_TRUE(location->HasSpecChecksum(0));
    EXPECT_EQ(location->SpecChecksum(0), "0");
}

TEST_F(MetaSearcherTest, TestBlockKeyWithMultipleLocations) {
    // 准备测试数据 - 使用相同的key添加多个location
    MetaSearcher::KeyVector keys = {12345}; // 只使用一个key

    // 创建多个不同的CacheLocation对象
    std::vector<LocationSpec> location_specs1 = {MetaSearcherTestHelper::CreateLocationSpec("tp0", "uri1")};
    std::vector<LocationSpec> location_specs2 = {MetaSearcherTestHelper::CreateLocationSpec("tp1", "uri2")};
    std::vector<LocationSpec> location_specs3 = {MetaSearcherTestHelper::CreateLocationSpec("tp2", "uri3")};

    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs1);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs2);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs3);

    // 将三个location添加到同一个key
    CacheLocationVector locations1 = {location1};
    CacheLocationVector locations2 = {location2};
    CacheLocationVector locations3 = {location3};

    // 分别调用三次BatchAddLocation，为同一个key添加三个不同的location
    std::vector<std::string> out_location_ids1, out_location_ids2, out_location_ids3;

    ErrorCode ec1 =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations1, out_location_ids1);
    ErrorCode ec2 =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations2, out_location_ids2);
    ErrorCode ec3 =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations3, out_location_ids3);

    // 验证结果
    EXPECT_EQ(ec1, ErrorCode::EC_OK);
    EXPECT_EQ(ec2, ErrorCode::EC_OK);
    EXPECT_EQ(ec3, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids1.size(), 1);
    EXPECT_EQ(out_location_ids2.size(), 1);
    EXPECT_EQ(out_location_ids3.size(), 1);

    // 验证添加的位置信息可以被检索到
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ErrorCode ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 1); // 只有一个key

    // 验证该key对应的location map包含三个location
    const auto &location_map = out_location_maps[0];
    EXPECT_EQ(location_map.size(), 3); // 应该有三个location

    // 验证三个location都存在且信息正确
    EXPECT_NE(location_map.find(out_location_ids1[0]), location_map.end());
    EXPECT_NE(location_map.find(out_location_ids2[0]), location_map.end());
    EXPECT_NE(location_map.find(out_location_ids3[0]), location_map.end());

    // 验证每个location的信息
    const auto &retrieved_location1 = *location_map.at(out_location_ids1[0]);
    EXPECT_EQ(retrieved_location1.type(), DataStorageType::DATA_STORAGE_TYPE_NFS);
    EXPECT_EQ(retrieved_location1.spec_size(), 1);
    EXPECT_EQ(retrieved_location1.SpecCount(), 1);

    const auto &retrieved_location2 = *location_map.at(out_location_ids2[0]);
    EXPECT_EQ(retrieved_location2.type(), DataStorageType::DATA_STORAGE_TYPE_HF3FS);
    EXPECT_EQ(retrieved_location2.spec_size(), 2);
    EXPECT_EQ(retrieved_location2.SpecCount(), 1);

    const auto &retrieved_location3 = *location_map.at(out_location_ids3[0]);
    EXPECT_EQ(retrieved_location3.type(), DataStorageType::DATA_STORAGE_TYPE_MOONCAKE);
    EXPECT_EQ(retrieved_location3.spec_size(), 3);
    EXPECT_EQ(retrieved_location3.SpecCount(), 1);
}

TEST_F(MetaSearcherTest, TestBatchDeleteLocations) {
    // 首先添加一些测试数据
    MetaSearcher::KeyVector keys = {5000, 6000, 7000};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs);

    CacheLocationVector locations = {location1, location2, location3};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 验证添加的位置信息可以被检索到
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (const auto &location_map : out_location_maps) {
        EXPECT_FALSE(location_map.empty());
        // 每个map应该只有一个location（我们刚添加的）
        EXPECT_EQ(location_map.size(), 1);
    }

    // 准备删除数据 - 删除前两个location
    LocationIdsPerKey delete_location_ids = {{out_location_ids[0]}, {out_location_ids[1]}, {"non_existent_id"}};
    MetaSearcher::KeyVector delete_keys = {5000, 6000, 7000}; // 对应的keys

    // 调用BatchDeleteLocations
    std::vector<std::vector<ErrorCode>> delete_results;
    ec = meta_searcher_->BatchDeleteLocations(
        request_context_.get(), delete_keys, delete_location_ids, delete_results, {}, true, true, false, false);

    // 验证结果
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(delete_results.size(), 3);
    ASSERT_EQ(delete_results[0].size(), 1);
    ASSERT_EQ(delete_results[1].size(), 1);
    ASSERT_EQ(delete_results[2].size(), 1);
    EXPECT_EQ(delete_results[0][0], ErrorCode::EC_OK);    // 成功删除第一个
    EXPECT_EQ(delete_results[1][0], ErrorCode::EC_OK);    // 成功删除第二个
    EXPECT_EQ(delete_results[2][0], ErrorCode::EC_NOENT); // 删除不存在的location应返回EC_NOENT

    // 验证删除后的状态
    out_location_maps.clear();
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    // 第一个key应该没有location了
    EXPECT_TRUE(out_location_maps[0].empty());

    // 第二个key应该没有location了
    EXPECT_TRUE(out_location_maps[1].empty());

    // 第三个key应该还有location
    EXPECT_FALSE(out_location_maps[2].empty());
    EXPECT_EQ(out_location_maps[2].size(), 1);

    // 验证第三个location仍然存在且信息正确
    auto it = out_location_maps[2].find(out_location_ids[2]);
    EXPECT_NE(it, out_location_maps[2].end());

    if (it != out_location_maps[2].end()) {
        const auto &location = *it->second;
        EXPECT_EQ(location.id(), out_location_ids[2]);
        EXPECT_EQ(location.status(), CLS_WRITING);
        EXPECT_EQ(location.type(), locations[2]->type());
    }

    // 测试错误情况：key和location_id数量不匹配
    MetaSearcher::KeyVector mismatched_keys = {5000, 6000}; // 只有两个
    LocationIdsPerKey mismatched_location_ids = {
        {out_location_ids[0]}, {out_location_ids[1]}, {out_location_ids[2]}}; // 三个

    ec = meta_searcher_->BatchDeleteLocations(
        request_context_.get(), mismatched_keys, mismatched_location_ids, delete_results, {}, true, true, false, false);
    EXPECT_EQ(ec, ErrorCode::EC_BADARGS);

    delete_results = {{EC_OK}};
    ec = meta_searcher_->BatchDeleteLocations(
        request_context_.get(), mismatched_keys, mismatched_location_ids, delete_results, {}, false, false, true, true);
    EXPECT_EQ(EC_BADARGS, ec);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_BADARGS}, {EC_BADARGS}, {EC_BADARGS}}), delete_results);
}

TEST_F(MetaSearcherTest, TestBatchDeleteLocationsTracksStorageUsage) {
    // 首先添加一些测试数据
    MetaSearcher::KeyVector keys = {5000, 6000, 7000};

    // 创建CacheLocation对象
    std::vector<LocationSpec> specs1(
        1, MetaSearcherTestHelper::CreateLocationSpec("nfs", "file:///tmp/test1/test.txt?offset=1&length=2&size=3"));
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs1);

    std::vector<LocationSpec> specs2(
        1, MetaSearcherTestHelper::CreateLocationSpec("hf3fs", "hf3fs:///tmp/test1/test.txt?offset=1&length=2&size=4"));
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, specs2);

    std::vector<LocationSpec> specs3(2,
                                     MetaSearcherTestHelper::CreateLocationSpec(
                                         "mooncake", "mooncake:///tmp/test1/test.txt?offset=1&length=2&size=5"));
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, specs3);

    CacheLocationVector locations = {location1, location2, location3};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 准备删除数据 - 删除前两个location
    LocationIdsPerKey delete_location_ids = {{out_location_ids[0]}, {out_location_ids[1]}, {"non_existent_id"}};
    MetaSearcher::KeyVector delete_keys = {5000, 6000, 7000}; // 对应的keys

    // 调用BatchDeleteLocations
    std::vector<std::vector<ErrorCode>> delete_results;
    ec = meta_searcher_->BatchDeleteLocations(
        request_context_.get(), delete_keys, delete_location_ids, delete_results, {}, true, true, false, false);

    // 验证结果
    EXPECT_EQ(0, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    EXPECT_EQ(0, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    EXPECT_EQ(10, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
}

class DuplicateLocationDeletesTest : public MetaSearcherTest {
public:
    static constexpr DataStorageType kStorageType = DataStorageType::DATA_STORAGE_TYPE_NFS;

    void SeedLocation(KeyType key,
                      const std::string &location_id,
                      uint64_t size,
                      CacheLocationStatus status = CLS_DELETING) {
        CacheLocationMapVector existing_locations;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, {}, existing_locations));
        ASSERT_EQ(1u, existing_locations.size());
        const auto initial_key_count = meta_indexer_->GetKeyCount();
        const bool creates_key = existing_locations[0].empty();
        std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks = {{
            {location_id,
             kStorageType,
             status,
             {LocationSpec("tp0", "file:///tmp/duplicate-location-delete?size=" + std::to_string(size))}},
        }};
        std::vector<ErrorCode> results;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, tasks, results));
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), results);
        ASSERT_EQ(initial_key_count + (creates_key ? 1 : 0), meta_indexer_->GetKeyCount());
    }

    ErrorCode Delete(bool use_cad,
                     const KeyVector &keys,
                     const LocationIdsPerKey &ids,
                     std::vector<std::vector<ErrorCode>> &results) {
        if (!use_cad) {
            return meta_searcher_->BatchDeleteLocations(
                request_context_.get(), keys, ids, results, {}, true, true, false, false);
        }
        std::vector<std::vector<MetaSearcher::LocationCADTask>> tasks(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            for (const auto &id : ids[i]) {
                tasks[i].push_back({id, CLS_DELETING});
            }
        }
        return meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, tasks, results);
    }
};

TEST_F(DuplicateLocationDeletesTest, RepeatedTargetsAccountOnceAndPreserveResultShape) {
    KeyType next_key = 91000;
    for (const bool use_cad : {false, true}) {
        for (size_t shape = 0; shape < 3; ++shape) {
            SCOPED_TRACE(::testing::Message() << "cad=" << use_cad << " shape=" << shape);
            const KeyType deleted_key = next_key++;
            const KeyType retained_key = next_key++;
            const uint64_t initial_usage = meta_indexer_->GetStorageUsageByType(kStorageType);
            const auto initial_key_count = meta_indexer_->GetKeyCount();
            SeedLocation(deleted_key, "deleted", 17);
            SeedLocation(retained_key, "retained", 101, CLS_SERVING);
            ASSERT_EQ(initial_usage + 118, meta_indexer_->GetStorageUsageByType(kStorageType));

            const std::vector<KeyVector> keys = {
                {deleted_key, deleted_key, deleted_key}, {deleted_key}, {deleted_key, deleted_key}};
            const std::vector<LocationIdsPerKey> ids = {
                {{"deleted"}, {"deleted"}, {"deleted"}},
                {{"deleted", "deleted", "deleted"}},
                {{"deleted", "deleted"}, {"deleted"}},
            };
            std::vector<std::vector<ErrorCode>> expected;
            for (const auto &row : ids[shape]) {
                expected.emplace_back(row.size(), EC_OK);
            }
            std::vector<std::vector<ErrorCode>> results;
            ASSERT_EQ(EC_OK, Delete(use_cad, keys[shape], ids[shape], results));
            EXPECT_EQ(expected, results);
            // A surviving location of the same type prevents saturating subtraction
            // from hiding repeated charges: 118 - 17 is 101, not 118 - 3 * 17.
            EXPECT_EQ(initial_usage + 101, meta_indexer_->GetStorageUsageByType(kStorageType));
            EXPECT_EQ(initial_key_count + 1, meta_indexer_->GetKeyCount());

            CacheLocationMapVector maps;
            ASSERT_EQ(EC_OK,
                      meta_searcher_->BatchGetLocation(request_context_.get(), {deleted_key, retained_key}, {}, maps));
            ASSERT_EQ(2u, maps.size());
            EXPECT_TRUE(maps[0].empty());
            EXPECT_EQ(1u, maps[1].count("retained"));

            for (auto &row : expected) {
                std::fill(row.begin(), row.end(), EC_NOENT);
            }
            ASSERT_EQ(EC_OK, Delete(use_cad, keys[shape], ids[shape], results));
            EXPECT_EQ(expected, results);
            EXPECT_EQ(initial_usage + 101, meta_indexer_->GetStorageUsageByType(kStorageType));
            EXPECT_EQ(initial_key_count + 1, meta_indexer_->GetKeyCount());
        }
    }
}

TEST_F(DuplicateLocationDeletesTest, DistinguishesKeysAndPreservesPerLocationMismatches) {
    KeyType next_key = 92000;
    for (const bool use_cad : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "cad=" << use_cad);
        const KeyType first_key = next_key++;
        const KeyType second_key = next_key++;
        const KeyType healthy_key = next_key++;
        const uint64_t initial_usage = meta_indexer_->GetStorageUsageByType(kStorageType);
        const auto initial_key_count = meta_indexer_->GetKeyCount();
        SeedLocation(first_key, "shared_id", 17);
        SeedLocation(second_key, "shared_id", 23);
        SeedLocation(first_key, "mismatch", 5, CLS_SERVING);
        SeedLocation(healthy_key, "healthy", 101, CLS_SERVING);

        CacheLocationMapVector before;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {first_key, second_key}, {}, before));
        ASSERT_EQ(2u, before.size());
        const std::string first_value = before[0].at("shared_id")->ToJsonString();
        const std::string second_value = before[1].at("shared_id")->ToJsonString();
        const KeyVector keys{first_key, second_key, first_key, first_key};
        const LocationIdsPerKey ids{{"shared_id"}, {"shared_id"}, {"mismatch", "shared_id"}, {"mismatch"}};
        std::vector<std::vector<ErrorCode>> results;
        if (use_cad) {
            ASSERT_EQ(EC_OK, Delete(true, keys, ids, results));
        } else {
            ASSERT_EQ(
                EC_OK,
                meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                     keys,
                                                     ids,
                                                     results,
                                                     {{first_value}, {second_value}, {"stale", first_value}, {"stale"}},
                                                     true,
                                                     true,
                                                     false,
                                                     false));
        }
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}, {EC_OK}, {EC_MISMATCH, EC_OK}, {EC_MISMATCH}}),
                  results);
        EXPECT_EQ(initial_usage + 106, meta_indexer_->GetStorageUsageByType(kStorageType));
        EXPECT_EQ(initial_key_count + 2, meta_indexer_->GetKeyCount());

        CacheLocationMapVector after;
        ASSERT_EQ(
            EC_OK,
            meta_searcher_->BatchGetLocation(request_context_.get(), {first_key, second_key, healthy_key}, {}, after));
        ASSERT_EQ(3u, after.size());
        ASSERT_EQ(1u, after[0].size());
        EXPECT_EQ(1u, after[0].count("mismatch"));
        EXPECT_TRUE(after[1].empty());
        EXPECT_EQ(1u, after[2].count("healthy"));
    }
}

TEST_F(DuplicateLocationDeletesTest, ConflictingConditionsRejectTheEntireBatchBeforeWriting) {
    KeyType next_key = 93000;
    for (const bool use_cad : {false, true}) {
        for (const bool across_rows : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "cad=" << use_cad << " across_rows=" << across_rows);
            const KeyType duplicate_key = next_key++;
            const KeyType other_key = next_key++;
            const uint64_t initial_usage = meta_indexer_->GetStorageUsageByType(kStorageType);
            const auto initial_key_count = meta_indexer_->GetKeyCount();
            SeedLocation(duplicate_key, "duplicate", 17);
            SeedLocation(other_key, "other", 101);
            CacheLocationMapVector before;
            ASSERT_EQ(EC_OK,
                      meta_searcher_->BatchGetLocation(request_context_.get(), {duplicate_key, other_key}, {}, before));
            ASSERT_EQ(2u, before.size());
            const std::string duplicate_value = before[0].at("duplicate")->ToJsonString();
            const std::string other_value = before[1].at("other")->ToJsonString();

            const KeyVector keys =
                across_rows ? KeyVector{duplicate_key, duplicate_key, other_key} : KeyVector{duplicate_key, other_key};
            const LocationIdsPerKey ids = across_rows ? LocationIdsPerKey{{"duplicate"}, {"duplicate"}, {"other"}}
                                                      : LocationIdsPerKey{{"duplicate", "duplicate"}, {"other"}};
            std::vector<std::vector<MetaSearcher::LocationCADTask>> tasks(ids.size());
            std::vector<std::vector<std::string>> expected_values(ids.size());
            std::vector<std::vector<ErrorCode>> expected_results;
            for (size_t i = 0; i < ids.size(); ++i) {
                expected_results.emplace_back(ids[i].size(), EC_BADARGS);
                for (size_t j = 0; j < ids[i].size(); ++j) {
                    const bool conflicting_slot = across_rows ? i == 1 : i == 0 && j == 1;
                    tasks[i].push_back({ids[i][j], conflicting_slot ? CLS_SERVING : CLS_DELETING});
                    expected_values[i].push_back(conflicting_slot
                                                     ? (across_rows ? "" : "different-generation")
                                                     : (keys[i] == duplicate_key ? duplicate_value : other_value));
                }
            }
            std::vector<std::vector<ErrorCode>> results;
            if (use_cad) {
                EXPECT_EQ(EC_BADARGS,
                          meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, tasks, results));
            } else {
                EXPECT_EQ(EC_BADARGS,
                          meta_searcher_->BatchDeleteLocations(
                              request_context_.get(), keys, ids, results, expected_values, true, true, false, false));
            }
            EXPECT_EQ(expected_results, results);
            EXPECT_EQ(initial_usage + 118, meta_indexer_->GetStorageUsageByType(kStorageType));
            EXPECT_EQ(initial_key_count + 2, meta_indexer_->GetKeyCount());
            CacheLocationMapVector after;
            ASSERT_EQ(EC_OK,
                      meta_searcher_->BatchGetLocation(request_context_.get(), {duplicate_key, other_key}, {}, after));
            ASSERT_EQ(2u, after.size());
            ASSERT_EQ(1u, after[0].count("duplicate"));
            ASSERT_EQ(1u, after[1].count("other"));
            EXPECT_EQ(duplicate_value, after[0].at("duplicate")->ToJsonString());
            EXPECT_EQ(other_value, after[1].at("other")->ToJsonString());
        }
    }
}

TEST_F(DuplicateLocationDeletesTest, DeleteFlagsAndMaintenanceReclaimFinalLocationsOnce) {
    KeyType next_key = 94000;
    for (const bool maintenance : {false, true}) {
        for (const bool adjust_usage : {false, true}) {
            for (const bool adjust_key_count : {false, true}) {
                SCOPED_TRACE(::testing::Message() << "maintenance=" << maintenance << " usage=" << adjust_usage
                                                  << " key_count=" << adjust_key_count);
                const KeyType deleted_key = next_key++;
                const KeyType healthy_key = next_key++;
                const uint64_t initial_usage = meta_indexer_->GetStorageUsageByType(kStorageType);
                const auto initial_key_count = meta_indexer_->GetKeyCount();
                SeedLocation(deleted_key, "first", 17);
                SeedLocation(deleted_key, "second", 19);
                SeedLocation(healthy_key, "healthy", 101, CLS_SERVING);
                CacheLocationMapVector before;
                ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {deleted_key}, {}, before));
                ASSERT_EQ(1u, before.size());
                const std::string first_value = before[0].at("first")->ToJsonString();
                const std::string second_value = before[0].at("second")->ToJsonString();

                std::vector<std::vector<ErrorCode>> results;
                ASSERT_EQ(
                    EC_OK,
                    meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                         {deleted_key, deleted_key, deleted_key},
                                                         {{"first", "second"}, {"first"}, {"second"}},
                                                         results,
                                                         {{first_value, second_value}, {first_value}, {second_value}},
                                                         adjust_usage,
                                                         adjust_key_count,
                                                         maintenance,
                                                         false));
                EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK, EC_OK}, {EC_OK}, {EC_OK}}), results);
                EXPECT_EQ(initial_usage + (adjust_usage ? 101 : 137),
                          meta_indexer_->GetStorageUsageByType(kStorageType));
                EXPECT_EQ(initial_key_count + (adjust_key_count ? 1 : 2), meta_indexer_->GetKeyCount());
                CacheLocationMapVector after;
                ASSERT_EQ(
                    EC_OK,
                    meta_searcher_->BatchGetLocation(request_context_.get(), {deleted_key, healthy_key}, {}, after));
                ASSERT_EQ(2u, after.size());
                EXPECT_TRUE(after[0].empty());
                EXPECT_EQ(1u, after[1].count("healthy"));
            }
        }
    }
}

TEST_F(DuplicateLocationDeletesTest, FailedBackendDeleteKeepsUsageUntilSuccessfulRetry) {
    auto *backend = ReplaceWithMaintenanceBarrierBackend();
    ASSERT_NE(nullptr, backend);
    KeyType next_key = 94500;
    for (const bool use_cad : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "cad=" << use_cad);
        const KeyType deleted_key = next_key++;
        const KeyType healthy_key = next_key++;
        const uint64_t initial_usage = meta_indexer_->GetStorageUsageByType(kStorageType);
        const auto initial_key_count = meta_indexer_->GetKeyCount();
        SeedLocation(deleted_key, "deleted", 17);
        SeedLocation(healthy_key, "healthy", 101, CLS_SERVING);
        const KeyVector keys{deleted_key, deleted_key};
        const LocationIdsPerKey ids{{"deleted", "deleted"}, {"deleted"}};

        backend->SetFailLocationDelete(true);
        std::vector<std::vector<ErrorCode>> results;
        EXPECT_EQ(EC_ERROR, Delete(use_cad, keys, ids, results));
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_ERROR, EC_ERROR}, {EC_ERROR}}), results);
        EXPECT_EQ(initial_usage + 118, meta_indexer_->GetStorageUsageByType(kStorageType));
        EXPECT_EQ(initial_key_count + 2, meta_indexer_->GetKeyCount());
        CacheLocationMapVector maps;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->BatchGetLocation(request_context_.get(), {deleted_key, healthy_key}, {}, maps));
        ASSERT_EQ(2u, maps.size());
        EXPECT_EQ(1u, maps[0].count("deleted"));
        EXPECT_EQ(1u, maps[1].count("healthy"));

        backend->SetFailLocationDelete(false);
        ASSERT_EQ(EC_OK, Delete(use_cad, keys, ids, results));
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK, EC_OK}, {EC_OK}}), results);
        EXPECT_EQ(initial_usage + 101, meta_indexer_->GetStorageUsageByType(kStorageType));
        EXPECT_EQ(initial_key_count + 1, meta_indexer_->GetKeyCount());
        ASSERT_EQ(EC_OK,
                  meta_searcher_->BatchGetLocation(request_context_.get(), {deleted_key, healthy_key}, {}, maps));
        ASSERT_EQ(2u, maps.size());
        EXPECT_TRUE(maps[0].empty());
        EXPECT_EQ(1u, maps[1].count("healthy"));
    }
}

TEST_F(DuplicateLocationDeletesTest, EmptyIdsAndRowsKeepTheirExistingResults) {
    KeyType next_key = 95000;
    for (const bool use_cad : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "cad=" << use_cad);
        const KeyType deleted_key = next_key++;
        const KeyType healthy_key = next_key++;
        const uint64_t initial_usage = meta_indexer_->GetStorageUsageByType(kStorageType);
        const auto initial_key_count = meta_indexer_->GetKeyCount();
        SeedLocation(deleted_key, "deleted", 17);
        SeedLocation(healthy_key, "healthy", 101, CLS_SERVING);
        CacheLocationMapVector before;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {deleted_key}, {}, before));
        ASSERT_EQ(1u, before.size());
        const std::string expected_value = before[0].at("deleted")->ToJsonString();
        const KeyVector keys{deleted_key, deleted_key, deleted_key};
        const LocationIdsPerKey ids{{}, {"", "deleted"}, {""}};
        std::vector<std::vector<ErrorCode>> results;
        if (use_cad) {
            ASSERT_EQ(EC_OK,
                      meta_searcher_->BatchCADLocationStatus(
                          request_context_.get(),
                          keys,
                          {{}, {{"", CLS_SERVING}, {"deleted", CLS_DELETING}}, {{"", CLS_WRITING}}},
                          results));
        } else {
            ASSERT_EQ(EC_OK,
                      meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                           keys,
                                                           ids,
                                                           results,
                                                           {{}, {"first", expected_value}, {"second"}},
                                                           true,
                                                           true,
                                                           false,
                                                           false));
        }
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{}, {EC_NOENT, EC_OK}, {EC_NOENT}}), results);
        EXPECT_EQ(initial_usage + 101, meta_indexer_->GetStorageUsageByType(kStorageType));
        EXPECT_EQ(initial_key_count + 1, meta_indexer_->GetKeyCount());

        results = {{EC_ERROR}};
        EXPECT_EQ(EC_OK, Delete(use_cad, {}, {}, results));
        EXPECT_TRUE(results.empty());
        EXPECT_EQ(initial_usage + 101, meta_indexer_->GetStorageUsageByType(kStorageType));
        EXPECT_EQ(initial_key_count + 1, meta_indexer_->GetKeyCount());
    }
}

TEST_F(DuplicateLocationDeletesTest, IncompleteResultsPreserveReportedOutcomesAndFailMissingSlots) {
    // MetaIndexer normally sizes every row before dispatch. Inject short results at the RMW boundary.
    static thread_local MetaIndexer::LocationResult reply(EC_OK);
    Stub stub;
    stub.set(
        ADDR(MetaIndexer, ReadModifyWriteLocation),
        +[](MetaIndexer *,
            RequestContext *,
            const KeyVector &,
            const LocationIdsPerKey &,
            const LocationModifierFunc &,
            bool,
            bool,
            LocationDeleteCheck) noexcept { return reply; });

    // The deduplicated rows are {a, b} and {c}. Both occurrences of b must get the same outcome.
    const KeyVector keys{2, 1, 1};
    const LocationIdsPerKey ids{{"c"}, {"b", "a"}, {"b"}};
    using Results = std::vector<std::vector<ErrorCode>>;
    const auto check = [&](ErrorCode batch_ec, const Results &rows, ErrorCode expected_ec, const Results &expected) {
        reply.ec = batch_ec;
        reply.per_location_error_codes = rows;
        for (const bool use_cad : {false, true}) {
            SCOPED_TRACE(::testing::Message()
                         << "cad=" << use_cad << " ec=" << batch_ec << " rows=" << ::testing::PrintToString(rows));
            Results results{{EC_OK}};
            EXPECT_EQ(expected_ec, Delete(use_cad, keys, ids, results));
            EXPECT_EQ(expected, results);
        }
    };

    const Results all_missing{{EC_ERROR}, {EC_ERROR, EC_ERROR}, {EC_ERROR}};
    check(EC_OK, {}, EC_ERROR, all_missing);
    check(EC_OK, {{}, {}}, EC_ERROR, all_missing);
    check(EC_OK, {{EC_OK, EC_NOENT}}, EC_PARTIAL_OK, {{EC_ERROR}, {EC_NOENT, EC_OK}, {EC_NOENT}});
    check(EC_OK, {{EC_OK}, {EC_MISMATCH}}, EC_PARTIAL_OK, {{EC_MISMATCH}, {EC_ERROR, EC_OK}, {EC_ERROR}});
    for (const auto ec : {EC_PARTIAL_OK, EC_IO_ERROR}) {
        check(ec, {{EC_OK}}, ec, {{EC_ERROR}, {EC_ERROR, EC_OK}, {EC_ERROR}});
    }
}

TEST_F(DuplicateLocationDeletesTest, PausedMutationsReturnEarlyWithoutOutOfBoundsAccess) {
    KeyType next_key = 96000;
    for (const bool use_cad : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "cad=" << use_cad);
        const KeyType key = next_key++;
        const uint64_t initial_usage = meta_indexer_->GetStorageUsageByType(kStorageType);
        const auto initial_key_count = meta_indexer_->GetKeyCount();
        SeedLocation(key, "deleted", 17);
        ASSERT_EQ(initial_usage + 17, meta_indexer_->GetStorageUsageByType(kStorageType));
        ASSERT_EQ(initial_key_count + 1, meta_indexer_->GetKeyCount());

        meta_indexer_->track_mutations_.store(true, std::memory_order_release);
        meta_indexer_->SetMutationsPaused(true);
        std::vector<std::vector<ErrorCode>> unique_results = {{EC_OK}};
        EXPECT_EQ(EC_SERVICE_NOT_LEADER, Delete(use_cad, {key}, {{"deleted"}}, unique_results));
        EXPECT_TRUE(unique_results.empty());

        std::vector<std::vector<ErrorCode>> dup_results = {{EC_OK, EC_OK}, {EC_OK}};
        EXPECT_EQ(EC_SERVICE_NOT_LEADER,
                  Delete(use_cad, {key, key}, {{"deleted", "deleted"}, {"deleted"}}, dup_results));
        EXPECT_TRUE(dup_results.empty());
        meta_indexer_->SetMutationsPaused(false);
        meta_indexer_->track_mutations_.store(false, std::memory_order_release);

        EXPECT_EQ(initial_usage + 17, meta_indexer_->GetStorageUsageByType(kStorageType));
        EXPECT_EQ(initial_key_count + 1, meta_indexer_->GetKeyCount());
        CacheLocationMapVector maps;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, {}, maps));
        ASSERT_EQ(1u, maps.size());
        EXPECT_EQ(1u, maps[0].count("deleted"));
    }
}

TEST_F(MetaSearcherTest, TestBatchDeleteLocationsCanPreserveKeyCountForUncertainAddRollback) {
    auto backend = ReplaceWithCommitThenFailUpsertBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType existing_key = 7100;
    const KeyType uncertain_key = 7200;
    auto location = MetaSearcherTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, MetaSearcherTestHelper::CreateDefaultLocationSpecs());

    std::vector<MetaSearcher::AddLocationResult> existing_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchAddLocation(request_context_.get(), {existing_key}, {location}, existing_results));
    ASSERT_EQ(1u, existing_results.size());
    ASSERT_EQ(EC_OK, existing_results[0].ec);
    ASSERT_EQ(1u, meta_indexer_->GetKeyCount());

    backend->SetFailUpsert(true);
    std::vector<MetaSearcher::AddLocationResult> uncertain_results;
    ASSERT_EQ(EC_ERROR,
              meta_searcher_->BatchAddLocation(request_context_.get(), {uncertain_key}, {location}, uncertain_results));
    ASSERT_EQ(1u, uncertain_results.size());
    ASSERT_EQ(EC_ERROR, uncertain_results[0].ec);
    ASSERT_FALSE(uncertain_results[0].location_id.empty());
    ASSERT_EQ(1u, meta_indexer_->GetKeyCount());

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {uncertain_key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    ASSERT_EQ(1u, location_maps[0].count(uncertain_results[0].location_id));

    std::vector<std::vector<ErrorCode>> delete_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(request_context_.get(),
                                                   {uncertain_key},
                                                   {{uncertain_results[0].location_id}},
                                                   delete_results,
                                                   {},
                                                   false,
                                                   false,
                                                   false,
                                                   false));
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), delete_results);
    EXPECT_EQ(1u, meta_indexer_->GetKeyCount());

    location_maps.clear();
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchGetLocation(request_context_.get(), {existing_key, uncertain_key}, mask, location_maps));
    ASSERT_EQ(2u, location_maps.size());
    EXPECT_EQ(1u, location_maps[0].count(existing_results[0].location_id));
    EXPECT_TRUE(location_maps[1].empty());
}

TEST_F(MetaSearcherTest, TestReconcileAddLocationRollbackClassifiesStates) {
    auto backend = ReplaceWithRollbackFaultBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType success_key = 7301;
    const KeyType uncertain_key = 7302;
    const KeyType no_id_key = 7303;
    const KeyType ghost_key = 7304;
    auto location = MetaSearcherTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, MetaSearcherTestHelper::CreateDefaultLocationSpecs());

    std::vector<MetaSearcher::AddLocationResult> success_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchAddLocation(request_context_.get(), {success_key}, {location}, success_results));
    ASSERT_EQ(1u, success_results.size());
    ASSERT_EQ(EC_OK, success_results[0].ec);
    ASSERT_FALSE(success_results[0].location_id.empty());

    backend->SetFailUpsert(true);
    std::vector<MetaSearcher::AddLocationResult> uncertain_results;
    ASSERT_EQ(EC_ERROR,
              meta_searcher_->BatchAddLocation(request_context_.get(), {uncertain_key}, {location}, uncertain_results));
    ASSERT_EQ(1u, uncertain_results.size());
    ASSERT_EQ(EC_ERROR, uncertain_results[0].ec);
    ASSERT_FALSE(uncertain_results[0].location_id.empty());
    backend->SetFailUpsert(false);

    // batch: confirmed success / uncertain with id / failed without id / failed with a ghost id
    const KeyVector keys = {success_key, uncertain_key, no_id_key, ghost_key};
    std::vector<MetaSearcher::AddLocationResult> add_results = {
        success_results[0], uncertain_results[0], {EC_ERROR, ""}, {EC_ERROR, "ghost_location_id"}};
    MetaSearcher::AddLocationRollbackPlan plan;
    ASSERT_EQ(EC_OK, meta_searcher_->ReconcileAddLocationRollback(request_context_.get(), keys, add_results, plan));

    EXPECT_EQ((KeyVector{success_key}), plan.pipeline_keys);
    EXPECT_EQ((std::vector<std::string>{success_results[0].location_id}), plan.pipeline_location_ids);
    std::vector<size_t> direct_indices = plan.direct_delete_indices;
    std::sort(direct_indices.begin(), direct_indices.end());
    // 1 = uncertain_key (metadata deleted), 2 = no_id_key, 3 = ghost_key (delete hit EC_NOENT).
    EXPECT_EQ((std::vector<size_t>{1, 2, 3}), direct_indices);

    // uncertain metadata is deleted; confirmed-success metadata is left for the delete pipeline.
    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchGetLocation(request_context_.get(), {success_key, uncertain_key}, mask, location_maps));
    ASSERT_EQ(2u, location_maps.size());
    EXPECT_EQ(1u, location_maps[0].count(success_results[0].location_id));
    EXPECT_TRUE(location_maps[1].empty());
}

TEST_F(MetaSearcherTest, TestCachedRollbackDeletesOnlyFailedLocationOnLocalMiss) {
    MaintenanceBarrierBackend *persistent = ReplaceWithCachedMaintenanceBarrierBackend();
    ASSERT_NE(nullptr, persistent);
    MetaStorageBackendManager &manager = *meta_indexer_->backend_manager_;
    ASSERT_FALSE(manager.IsMemoryPrimary());
    MetaLocalBackend &local = static_cast<MetaLocalBackend &>(*manager.cache_backend_);

    const KeyType key = 7305;
    const std::vector<LocationSpec> specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    auto serving =
        std::make_shared<CacheLocation>("serving", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs);
    auto writing =
        std::make_shared<CacheLocation>("writing", CLS_WRITING, DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs);
    const CacheLocationMapVector new_location{{{writing->id(), writing}}};
    const PropertyMapVector properties(1);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              persistent->Upsert(nullptr, {key}, {{{serving->id(), serving}}}, properties));
    const std::vector<ErrorCode> written = persistent->Upsert(nullptr, {key}, new_location, properties);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, written);
    // Model capacity running out between the persistent write and the conditional cache insert.
    local.cache_->SetCapacity(0);
    const std::vector<ErrorCode> cached = local.Upsert(nullptr, {key}, new_location, properties, written);
    ASSERT_EQ(std::vector<ErrorCode>{EC_NOSPC}, cached);

    std::vector<std::vector<ErrorCode>> results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchDeleteLocations(
                  request_context_.get(), {key}, {{writing->id()}}, results, {}, true, true, false, false));
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}}), results);
    const LocationIdsPerKey ids{{writing->id(), serving->id()}};
    LocationsPerKey locations;
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK, EC_OK}}),
              persistent->GetLocations(nullptr, {key}, ids, locations));

    const MetaSearcher::AddLocationResult failed{cached.front(), writing->id()};
    MetaSearcher::AddLocationRollbackPlan plan;
    ASSERT_EQ(EC_OK,
              meta_searcher_->ReconcileAddLocationRollback(request_context_.get(), {key, key}, {failed, failed}, plan));
    EXPECT_EQ((std::vector<size_t>{0, 1}), plan.direct_delete_indices);
    EXPECT_EQ(std::vector<std::string>{"sync"}, persistent->Events());
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT, EC_OK}}),
              persistent->GetLocations(nullptr, {key}, ids, locations));
    ASSERT_EQ(1u, locations.size());
    ASSERT_EQ(2u, locations.front().size());
    ASSERT_NE(nullptr, locations.front()[1]);
    EXPECT_EQ(CLS_SERVING, locations.front()[1]->status());
}

TEST_F(MetaSearcherTest, TestMemoryPrimaryFailedAddFollowsPhaseWriteOrder) {
    auto *backup = ReplaceWithRollbackFaultBackend();
    auto local = std::make_unique<MetaLocalBackend>();
    auto config = ConstructMetaStorageBackendConfig();
    config->SetStorageUri("local://cache?capacity=1&num_shard_bits=0");
    ASSERT_EQ(EC_OK, local->Init("test", config));
    ASSERT_EQ(EC_OK, local->Open());
    auto &manager = *meta_indexer_->backend_manager_;
    manager.cache_backend_ = std::move(local);
    manager.memory_primary_ = true;
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    auto specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    specs[0].set_uri("file:///tmp/rollback?size=1&padding=" + std::string(2 * 1024 * 1024, 'x'));
    auto location = std::make_shared<CacheLocation>(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs);
    std::vector<MetaSearcher::AddLocationResult> added;
    EXPECT_NE(EC_OK, meta_searcher_->BatchAddLocation(request_context_.get(), {42}, {location}, added));
    ASSERT_EQ(1, added.size());
    ASSERT_EQ(EC_NOSPC, added[0].ec);
    ASSERT_FALSE(added[0].location_id.empty());
    LocationsPerKey persistent;
    // Capacity admission rejects the write before mutating the persistent
    // backend in both Recover and Running phases.
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}}),
              backup->GetLocations(nullptr, {42}, {{added[0].location_id}}, persistent));
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    std::vector<MetaSearcher::AddLocationResult> running_added;
    EXPECT_NE(EC_OK, meta_searcher_->BatchAddLocation(request_context_.get(), {43}, {location}, running_added));
    ASSERT_EQ(EC_NOSPC, running_added[0].ec);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}}),
              backup->GetLocations(nullptr, {43}, {{running_added[0].location_id}}, persistent));
    backup->SetFailSync(true);
    MetaSearcher::AddLocationRollbackPlan plan;
    running_added.push_back({EC_ERROR, ""});
    ASSERT_EQ(EC_OK,
              meta_searcher_->ReconcileAddLocationRollback(request_context_.get(), {43, 44}, running_added, plan));
    // The delete returned EC_NOENT. Only the result without an id can release its URI when Sync fails.
    EXPECT_THAT(plan.direct_delete_indices, testing::ElementsAre(1));
    EXPECT_EQ(0, meta_indexer_->GetKeyCount());
}

TEST_F(MetaSearcherTest, TestMemoryPrimaryDestructiveCasDoesNotSyncInsideRmw) {
    auto *backup = ReplaceWithRollbackFaultBackend();
    auto local = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, local->Init("test", ConstructMetaStorageBackendConfig()));
    ASSERT_EQ(EC_OK, local->Open());
    auto &manager = *meta_indexer_->backend_manager_;
    manager.cache_backend_ = std::move(local);
    manager.memory_primary_ = true;
    auto location = std::make_shared<CacheLocation>(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, MetaSearcherTestHelper::CreateDefaultLocationSpecs());
    location->set_status(CLS_SERVING);
    std::vector<MetaSearcher::AddLocationResult> added;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchAddLocation(request_context_.get(), {42}, {location}, added));
    const auto &id = added[0].location_id;
    std::vector<std::vector<ErrorCode>> results;
    backup->SetFailSync(true);
    // Status CAS only commits metadata. SchedulePlanExecutor performs the
    // Sync barrier after this RMW releases the shard lock.
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchCASLocationStatus(
                  request_context_.get(), {42}, {{{id, CLS_WRITING, CLS_SERVING}}}, results));
    const std::vector<std::vector<MetaSearcher::LocationCASTask>> tasks{{{id, CLS_SERVING, CLS_DELETING}}};
    EXPECT_EQ(EC_OK, meta_searcher_->BatchCASLocationStatus(request_context_.get(), {42}, tasks, results, true));
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), results);
    CacheLocationMapVector maps;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.GetLocationsFromPrimary(nullptr, {42}, maps));
    EXPECT_EQ(CLS_DELETING, maps[0].at(id)->status());
}

TEST_F(MetaSearcherTest, TestReconcileAddLocationRollbackRejectsShapeMismatch) {
    MetaSearcher::AddLocationRollbackPlan plan;
    plan.pipeline_keys = {42};
    plan.pipeline_location_ids = {"stale_id"};
    plan.direct_delete_indices = {0};

    EXPECT_EQ(EC_BADARGS,
              meta_searcher_->ReconcileAddLocationRollback(request_context_.get(), {1, 2}, {{EC_OK, "some_id"}}, plan));
    EXPECT_TRUE(plan.pipeline_keys.empty());
    EXPECT_TRUE(plan.pipeline_location_ids.empty());
    EXPECT_TRUE(plan.direct_delete_indices.empty());
}

TEST_F(MetaSearcherTest, TestClassifyAddLocationRollbackWithoutMetadata) {
    // Metadata-free classification: confirmed-success -> pipeline, no id ->
    // direct delete, uncertain (id present but non-OK) stays unclassified so
    // its URI is retained.
    const KeyVector keys = {8101, 8102, 8103};
    const std::vector<MetaSearcher::AddLocationResult> add_results = {
        {EC_OK, "confirmed_id"}, {EC_ERROR, "uncertain_id"}, {EC_ERROR, ""}};
    MetaSearcher::AddLocationRollbackPlan plan;
    plan.pipeline_keys = {42};
    plan.pipeline_location_ids = {"stale_id"};
    plan.direct_delete_indices = {0};

    EXPECT_EQ(1u, MetaSearcher::ClassifyAddLocationRollback(keys, add_results, plan));
    EXPECT_EQ((KeyVector{8101}), plan.pipeline_keys);
    EXPECT_EQ((std::vector<std::string>{"confirmed_id"}), plan.pipeline_location_ids);
    // 2 = no_id_key; index 1 (uncertain) is intentionally absent so its URI is retained.
    EXPECT_EQ((std::vector<size_t>{2}), plan.direct_delete_indices);
}

TEST_F(MetaSearcherTest, TestReconcileAddLocationRollbackRetainsUrisOnDeleteError) {
    auto backend = ReplaceWithRollbackFaultBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType uncertain_key = 7400;
    auto location = MetaSearcherTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, MetaSearcherTestHelper::CreateDefaultLocationSpecs());

    backend->SetFailUpsert(true);
    std::vector<MetaSearcher::AddLocationResult> uncertain_results;
    ASSERT_EQ(EC_ERROR,
              meta_searcher_->BatchAddLocation(request_context_.get(), {uncertain_key}, {location}, uncertain_results));
    ASSERT_EQ(1u, uncertain_results.size());
    ASSERT_FALSE(uncertain_results[0].location_id.empty());

    backend->SetGetLocationsFailedKey(uncertain_key);
    MetaSearcher::AddLocationRollbackPlan plan;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->ReconcileAddLocationRollback(request_context_.get(), {uncertain_key}, uncertain_results, plan));
    EXPECT_TRUE(plan.pipeline_keys.empty());
    EXPECT_TRUE(plan.direct_delete_indices.empty());

    // metadata state unconfirmed: the location stays and the URI must be retained.
    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {uncertain_key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    EXPECT_EQ(1u, location_maps[0].count(uncertain_results[0].location_id));
}

TEST_F(MetaSearcherTest, TestReconcileAddLocationRollbackRetainsUrisWhenSyncFails) {
    auto backend = ReplaceWithRollbackFaultBackend();
    ASSERT_NE(nullptr, backend);

    const KeyType uncertain_key = 7500;
    auto location = MetaSearcherTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, MetaSearcherTestHelper::CreateDefaultLocationSpecs());

    backend->SetFailUpsert(true);
    std::vector<MetaSearcher::AddLocationResult> uncertain_results;
    ASSERT_EQ(EC_ERROR,
              meta_searcher_->BatchAddLocation(request_context_.get(), {uncertain_key}, {location}, uncertain_results));
    ASSERT_EQ(1u, uncertain_results.size());
    ASSERT_FALSE(uncertain_results[0].location_id.empty());
    backend->SetFailUpsert(false);

    backend->SetFailSync(true);
    MetaSearcher::AddLocationRollbackPlan plan;
    ASSERT_EQ(
        EC_OK,
        meta_searcher_->ReconcileAddLocationRollback(request_context_.get(), {uncertain_key}, uncertain_results, plan));
    EXPECT_TRUE(plan.pipeline_keys.empty());
    // metadata was deleted in memory but the delete could not be synced: retain the URI.
    EXPECT_TRUE(plan.direct_delete_indices.empty());

    std::vector<CacheLocationMap> location_maps;
    BlockMask mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {uncertain_key}, mask, location_maps));
    ASSERT_EQ(1u, location_maps.size());
    // Unlike RetainsUrisOnDeleteError (location still present), here the in-memory
    // delete succeeded and only the sync failed, so the map is empty.
    EXPECT_TRUE(location_maps[0].empty());
}

TEST_F(MetaSearcherTest, TestBatchVsSequentialPerformance) {
    const size_t num_keys = 100;
    MetaSearcher::KeyVector keys;
    CacheLocationVector locations;

    for (size_t i = 0; i < num_keys; i++) {
        keys.push_back(10000 + i);

        auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
        CacheLocationConstPtr location =
            MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
        locations.push_back(location);
    }

    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);

    std::vector<CacheLocationStatus> statuses(out_location_ids.size(), CacheLocationStatus::CLS_SERVING);
    // 构建批量任务，每个key对应一个任务
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> batch_tasks;
    batch_tasks.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_location_ids[i], statuses[i]});
        batch_tasks.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    auto batch_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i <= 100; ++i) {
        CacheLocationVector out_locations;
        BlockMask mask; // 空mask，不跳过任何元素
        ec = meta_searcher_->PrefixMatch(request_context_.get(), keys, mask, out_locations, &policy_);
        EXPECT_EQ(ec, ErrorCode::EC_OK);
        EXPECT_EQ(out_locations.size(), num_keys);
    }
    auto batch_end = std::chrono::high_resolution_clock::now();
    auto batch_duration = std::chrono::duration_cast<std::chrono::microseconds>(batch_end - batch_start);
    KVCM_LOG_INFO("Batch PrefixMatch duration for 100 runs: %ld ms", batch_duration.count() / 1000);
    KVCM_LOG_INFO("Average per run: %.2f ms", batch_duration.count() / 100000.0);

    auto sequential_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i <= 100; ++i) {
        CacheLocationVector out_locations;
        BlockMask mask;
        ErrorCode result_ec = ErrorCode::EC_OK;
        for (size_t j = 0; j < keys.size(); ++j) {
            MetaSearcher::KeyVector single_key = {keys[j]};
            result_ec = meta_searcher_->PrefixMatch(request_context_.get(), single_key, mask, out_locations, &policy_);
            if (result_ec != ErrorCode::EC_OK) {
                break;
            }
        }
        EXPECT_EQ(result_ec, ErrorCode::EC_OK);
    }
    auto sequential_end = std::chrono::high_resolution_clock::now();
    auto sequential_duration = std::chrono::duration_cast<std::chrono::microseconds>(sequential_end - sequential_start);
    KVCM_LOG_INFO("Sequential PrefixMatch duration for 100 runs: %ld ms", sequential_duration.count() / 1000);
    KVCM_LOG_INFO("Average per run: %.2f ms", sequential_duration.count() / 100000.0);
}

TEST_F(MetaSearcherTest, TestBatchCASLocationStatus) {
    // 准备测试数据
    MetaSearcher::KeyVector keys = {100, 200, 300};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs);

    CacheLocationVector locations = {location1, location2, location3};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 验证初始状态为CLS_WRITING
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (size_t i = 0; i < out_location_maps.size(); i++) {
        const auto &location_map = out_location_maps[i];
        EXPECT_FALSE(location_map.empty());
        EXPECT_EQ(location_map.size(), 1);

        // 验证location信息
        auto it = location_map.find(out_location_ids[i]);
        EXPECT_NE(it, location_map.end());

        if (it != location_map.end()) {
            const auto &location = *it->second;
            EXPECT_EQ(location.id(), out_location_ids[i]);
            EXPECT_EQ(location.status(), CLS_WRITING); // 初始状态应为CLS_WRITING
        }
    }

    // 准备CAS任务：将状态从WRITING更新为SERVING
    std::vector<std::vector<MetaSearcher::LocationCASTask>> batch_tasks;
    for (size_t i = 0; i < keys.size(); i++) {
        std::vector<MetaSearcher::LocationCASTask> tasks;
        tasks.push_back({out_location_ids[i], CLS_WRITING, CLS_SERVING}); // 从WRITING状态更新为SERVING状态
        batch_tasks.push_back(tasks);
    }

    // 调用BatchCASLocationStatus
    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchCASLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_batch_results.size(), 3);

    // 验证每个任务的结果
    for (const auto &results : out_batch_results) {
        EXPECT_EQ(results.size(), 1);            // 每个key只有一个任务
        EXPECT_EQ(results[0], ErrorCode::EC_OK); // 应该成功
    }

    // 验证状态已更新
    out_location_maps.clear();
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (size_t i = 0; i < out_location_maps.size(); i++) {
        const auto &location_map = out_location_maps[i];
        EXPECT_FALSE(location_map.empty());
        EXPECT_EQ(location_map.size(), 1);

        // 验证location信息
        auto it = location_map.find(out_location_ids[i]);
        EXPECT_NE(it, location_map.end());

        if (it != location_map.end()) {
            const auto &location = *it->second;
            EXPECT_EQ(location.id(), out_location_ids[i]);
            EXPECT_EQ(location.status(), CLS_SERVING); // 状态应已更新为SERVING
            EXPECT_EQ(location.type(), locations[i]->type());
        }
    }

    // 再次尝试CAS操作，这次应该失败，因为状态已经不是WRITING了
    std::vector<std::vector<MetaSearcher::LocationCASTask>> batch_tasks_fail;
    for (size_t i = 0; i < keys.size(); i++) {
        std::vector<MetaSearcher::LocationCASTask> tasks;
        tasks.push_back(
            {out_location_ids[i], CLS_WRITING, CLS_DELETING}); // 从WRITING状态更新为DELETING状态，但实际是SERVING
        batch_tasks_fail.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> out_batch_results_fail;
    ec = meta_searcher_->BatchCASLocationStatus(request_context_.get(), keys, batch_tasks_fail, out_batch_results_fail);
    EXPECT_EQ(ec, ErrorCode::EC_OK); // 整体操作成功，但单个任务会失败

    // 验证CAS失败的结果
    for (const auto &results : out_batch_results_fail) {
        EXPECT_EQ(results.size(), 1);                  // 每个key只有一个任务
        EXPECT_EQ(results[0], ErrorCode::EC_MISMATCH); // 应该失败，因为状态不匹配
    }
}

TEST_F(MetaSearcherTest, TestBatchCASLocationStatusChecksExactLocationValue) {
    MetaSearcher::KeyVector keys = {150};
    auto location = MetaSearcherTestHelper::CreateCacheLocation(
        DataStorageType::DATA_STORAGE_TYPE_NFS, 1, MetaSearcherTestHelper::CreateDefaultLocationSpecs());
    CacheLocationVector locations = {location};
    std::vector<std::string> location_ids;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, location_ids));
    ASSERT_EQ(1u, location_ids.size());

    std::vector<std::vector<MetaSearcher::LocationCASTask>> mismatch_tasks = {{
        MetaSearcher::LocationCASTask{location_ids[0], CLS_WRITING, CLS_DELETING, "stale serialized location"},
    }};
    std::vector<std::vector<ErrorCode>> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchCASLocationStatus(request_context_.get(), keys, mismatch_tasks, results));
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_MISMATCH}}), results);

    std::vector<CacheLocationMap> location_maps;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, empty_mask, location_maps));
    ASSERT_EQ(CLS_WRITING, location_maps[0].at(location_ids[0])->status());

    const std::string expected_value = location_maps[0].at(location_ids[0])->ToJsonString();
    std::vector<std::vector<MetaSearcher::LocationCASTask>> matching_tasks = {{
        MetaSearcher::LocationCASTask{location_ids[0], CLS_WRITING, CLS_DELETING, expected_value},
    }};
    ASSERT_EQ(EC_OK, meta_searcher_->BatchCASLocationStatus(request_context_.get(), keys, matching_tasks, results));
    ASSERT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}), results);
}

TEST_F(MetaSearcherTest, TestBatchCADLocationStatus) {
    // 准备测试数据
    MetaSearcher::KeyVector keys = {400, 500, 600};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, location_specs);
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, location_specs);

    CacheLocationVector locations = {location1, location2, location3};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 首先将状态更新为DELETING
    std::vector<CacheLocationStatus> new_statuses = {CLS_DELETING, CLS_DELETING, CLS_DELETING};
    // 构建批量任务，每个key对应一个任务
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> update_batch_tasks;
    update_batch_tasks.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_location_ids[i], new_statuses[i]});
        update_batch_tasks.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> update_out_batch_results;
    ec = meta_searcher_->BatchUpdateLocationStatus(
        request_context_.get(), keys, update_batch_tasks, update_out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);

    // 准备CAD任务：删除状态为DELETING的位置
    std::vector<std::vector<MetaSearcher::LocationCADTask>> batch_tasks;
    for (size_t i = 0; i < keys.size(); i++) {
        std::vector<MetaSearcher::LocationCADTask> tasks;
        tasks.push_back({out_location_ids[i], CLS_DELETING}); // 删除状态为DELETING的位置
        batch_tasks.push_back(tasks);
    }

    // 调用BatchCADLocationStatus
    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_batch_results.size(), 3);

    // 验证每个任务的结果
    for (const auto &results : out_batch_results) {
        EXPECT_EQ(results.size(), 1);            // 每个key只有一个任务
        EXPECT_EQ(results[0], ErrorCode::EC_OK); // 应该成功
    }

    // 验证位置已被删除
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask; // 空mask，不跳过任何元素

    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 3);

    for (const auto &location_map : out_location_maps) {
        // 由于位置已被删除，location_map应该是空的
        EXPECT_TRUE(location_map.empty());
    }

    // 再次尝试CAD操作，这次应该失败，因为位置已经不存在了
    std::vector<std::vector<MetaSearcher::LocationCADTask>> batch_tasks_fail;
    for (size_t i = 0; i < keys.size(); i++) {
        std::vector<MetaSearcher::LocationCADTask> tasks;
        tasks.push_back({out_location_ids[i], CLS_DELETING}); // 尝试删除已不存在的位置
        batch_tasks_fail.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> out_batch_results_fail;
    ec = meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, batch_tasks_fail, out_batch_results_fail);
    EXPECT_EQ(ec, ErrorCode::EC_OK); // location已删除，不存在，会SKIP并返回OK。

    // 验证CAD失败的结果
    for (const auto &results : out_batch_results_fail) {
        EXPECT_EQ(results.size(), 1); // 每个key只有一个任务
        // 位置不存在时，可能返回EC_NOENT或EC_IO_ERROR
        EXPECT_TRUE(results[0] == ErrorCode::EC_NOENT); // 应该失败，因为位置不存在
    }
}

TEST_F(MetaSearcherTest, TestBatchCADLocationStatus2) {
    // 准备测试数据
    MetaSearcher::KeyVector keys = {400, 500, 600};

    // 创建CacheLocation对象
    std::vector<LocationSpec> specs1(
        1, MetaSearcherTestHelper::CreateLocationSpec("nfs", "file:///tmp/test1/test.txt?offset=1&length=2&size=3"));
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs1);

    std::vector<LocationSpec> specs2(
        1, MetaSearcherTestHelper::CreateLocationSpec("hf3fs", "hf3fs:///tmp/test1/test.txt?offset=1&length=2&size=4"));
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 2, specs2);

    std::vector<LocationSpec> specs3(2,
                                     MetaSearcherTestHelper::CreateLocationSpec(
                                         "mooncake", "mooncake:///tmp/test1/test.txt?offset=1&length=2&size=5"));
    CacheLocationConstPtr location3 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 3, specs3);

    CacheLocationVector locations = {location1, location2, location3};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 3);

    // 首先将状态更新为DELETING
    std::vector<CacheLocationStatus> new_statuses = {CLS_DELETING, CLS_DELETING, CLS_DELETING};
    // 构建批量任务，每个key对应一个任务
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> update_batch_tasks;
    update_batch_tasks.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_location_ids[i], new_statuses[i]});
        update_batch_tasks.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> update_out_batch_results;
    ec = meta_searcher_->BatchUpdateLocationStatus(
        request_context_.get(), keys, update_batch_tasks, update_out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);

    // 准备CAD任务：删除状态为DELETING的位置
    std::vector<std::vector<MetaSearcher::LocationCADTask>> batch_tasks;
    for (size_t i = 0; i < keys.size(); i++) {
        std::vector<MetaSearcher::LocationCADTask> tasks;
        tasks.push_back({out_location_ids[i], CLS_DELETING}); // 删除状态为DELETING的位置
        batch_tasks.push_back(tasks);
    }

    // 调用BatchCADLocationStatus
    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_batch_results.size(), 3);

    EXPECT_EQ(0, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_NFS));
    EXPECT_EQ(0, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_HF3FS));
    EXPECT_EQ(0, meta_indexer_->GetStorageUsageByType(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE));
}

TEST_F(MetaSearcherTest, TestBatchCASLocationStatusMultipleTasksPerKey) {
    // 测试一个key对应多个CAS任务的情况
    MetaSearcher::KeyVector keys = {700};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);

    CacheLocationVector locations = {location1};

    // 添加位置信息
    std::vector<std::string> out_location_ids;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations, out_location_ids);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids.size(), 1);

    // 添加第二个位置到同一个key
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 1, location_specs);
    std::vector<std::string> out_location_ids2;
    ec = BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, {location2}, out_location_ids2);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids2.size(), 1);

    // 验证现在这个key有两个位置
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask;
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 1);
    EXPECT_EQ(out_location_maps[0].size(), 2); // 应该有两个位置

    // 准备CAS任务：对同一个key的两个位置进行状态更新
    std::vector<std::vector<MetaSearcher::LocationCASTask>> batch_tasks;
    std::vector<MetaSearcher::LocationCASTask> tasks;
    tasks.push_back({out_location_ids[0], CLS_WRITING, CLS_SERVING});   // 更新第一个位置
    tasks.push_back({out_location_ids2[0], CLS_WRITING, CLS_DELETING}); // 更新第二个位置
    batch_tasks.push_back(tasks);

    // 调用BatchCASLocationStatus
    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchCASLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_batch_results.size(), 1);
    EXPECT_EQ(out_batch_results[0].size(), 2); // 应该有两个结果

    // 验证结果
    EXPECT_EQ(out_batch_results[0][0], ErrorCode::EC_OK); // 第一个位置更新成功
    EXPECT_EQ(out_batch_results[0][1], ErrorCode::EC_OK); // 第二个位置更新成功

    // 验证状态已更新
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 1);
    EXPECT_EQ(out_location_maps[0].size(), 2); // 仍然有两个位置

    // 检查每个位置的状态
    auto it1 = out_location_maps[0].find(out_location_ids[0]);
    auto it2 = out_location_maps[0].find(out_location_ids2[0]);
    EXPECT_NE(it1, out_location_maps[0].end());
    EXPECT_NE(it2, out_location_maps[0].end());
    EXPECT_EQ(it1->second->status(), CLS_SERVING);
    EXPECT_EQ(it2->second->status(), CLS_DELETING);
}

TEST_F(MetaSearcherTest, TestBatchCADLocationStatusMultipleTasksPerKey) {
    // 测试一个key对应多个CAD任务的情况
    MetaSearcher::KeyVector keys = {800};

    // 创建CacheLocation对象
    auto location_specs = MetaSearcherTestHelper::CreateDefaultLocationSpecs();
    CacheLocationConstPtr location1 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, location_specs);
    CacheLocationConstPtr location2 =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_HF3FS, 1, location_specs);

    // 添加第一个位置信息
    CacheLocationVector locations1 = {location1};
    std::vector<std::string> out_location_ids1;
    ErrorCode ec =
        BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations1, out_location_ids1);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids1.size(), 1);

    // 添加第二个位置到同一个key
    CacheLocationVector locations2 = {location2};
    std::vector<std::string> out_location_ids2;
    ec = BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations2, out_location_ids2);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_ids2.size(), 1);

    // 合并位置ID
    std::vector<std::string> out_location_ids = {out_location_ids1[0], out_location_ids2[0]};

    // 验证位置已添加
    std::vector<CacheLocationMap> out_location_maps;
    BlockMask mask;
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 1);
    EXPECT_EQ(out_location_maps[0].size(), 2); // 应该有两个位置
    for (const auto &loc_pair : out_location_maps[0]) {
        EXPECT_EQ(loc_pair.second->status(), CLS_WRITING);
    }

    // 将第一个位置的状态都更新为DELETING
    std::vector<CacheLocationStatus> new_statuses1 = {CLS_DELETING};
    // 构建批量任务，每个key对应一个任务
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> batch_tasks1;
    batch_tasks1.reserve(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        if (i < out_location_ids1.size()) {
            tasks.push_back({out_location_ids1[i], new_statuses1[0]});
        }
        batch_tasks1.push_back(tasks);
    }

    std::vector<std::vector<ErrorCode>> out_batch_results1;
    ec = meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, batch_tasks1, out_batch_results1);
    EXPECT_EQ(ec, ErrorCode::EC_OK);

    // 验证状态已更新
    out_location_maps.clear();
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 1);
    EXPECT_EQ(out_location_maps[0].size(), 2); // 仍然有两个位置
    auto it1 = out_location_maps[0].find(out_location_ids[0]);
    auto it2 = out_location_maps[0].find(out_location_ids[1]);
    EXPECT_NE(it1, out_location_maps[0].end());
    EXPECT_NE(it2, out_location_maps[0].end());
    EXPECT_EQ(it1->second->status(), CLS_DELETING);
    EXPECT_EQ(it2->second->status(), CLS_WRITING);

    // CAD任务：删除状态为DELETING的两个位置
    std::vector<std::vector<MetaSearcher::LocationCADTask>> batch_tasks;
    std::vector<MetaSearcher::LocationCADTask> tasks;
    tasks.push_back({out_location_ids[0], CLS_DELETING}); // 删除第一个位置
    tasks.push_back({out_location_ids[1], CLS_DELETING}); // 删除第二个位置
    batch_tasks.push_back(tasks);
    // 调用BatchCADLocationStatus
    std::vector<std::vector<ErrorCode>> out_batch_results;
    ec = meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_batch_results.size(), 1);
    EXPECT_EQ(out_batch_results[0].size(), 2); // 应该有两个结果
    // 验证结果
    EXPECT_EQ(out_batch_results[0][0], ErrorCode::EC_OK);       // 第一个位置删除成功
    EXPECT_EQ(out_batch_results[0][1], ErrorCode::EC_MISMATCH); // 第二个位置状态不匹配

    // CAD任务：删除状态为WRITING的两个位置
    batch_tasks.clear();
    tasks.clear();
    tasks.push_back({out_location_ids[0], CLS_WRITING}); // 删除第一个位置
    tasks.push_back({out_location_ids[1], CLS_WRITING}); // 删除第二个位置
    batch_tasks.push_back(tasks);
    // 调用BatchCADLocationStatus
    out_batch_results.clear();
    ec = meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_batch_results.size(), 1);
    EXPECT_EQ(out_batch_results[0].size(), 2); // 应该有两个结果
    // 验证结果
    EXPECT_EQ(out_batch_results[0][0], ErrorCode::EC_NOENT); // 第一个位置不存在
    EXPECT_EQ(out_batch_results[0][1], ErrorCode::EC_OK);    // 第二个位置删除成功

    // 验证两个位置均被删除
    out_location_maps.clear();
    ec = meta_searcher_->BatchGetLocation(request_context_.get(), keys, mask, out_location_maps);
    EXPECT_EQ(ec, ErrorCode::EC_OK);
    EXPECT_EQ(out_location_maps.size(), 1);
    EXPECT_TRUE(out_location_maps[0].empty()); // 应该为空
}

TEST_F(MetaSearcherTest, TestBatchCASLocationStatusErrorCases) {
    // 测试错误情况：keys和batch_tasks大小不匹配
    MetaSearcher::KeyVector keys = {900, 901};
    std::vector<std::vector<MetaSearcher::LocationCASTask>> batch_tasks;
    std::vector<MetaSearcher::LocationCASTask> tasks;
    tasks.push_back({"location_id_1", CLS_NEW, CLS_SERVING});
    batch_tasks.push_back(tasks);
    // 注意：这里batch_tasks只有一个元素，而keys有两个元素，应该返回EC_BADARGS

    std::vector<std::vector<ErrorCode>> out_batch_results;
    ErrorCode ec = meta_searcher_->BatchCASLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_BADARGS);
}

TEST_F(MetaSearcherTest, TestBatchCADLocationStatusErrorCases) {
    // 测试错误情况：keys和batch_tasks大小不匹配
    MetaSearcher::KeyVector keys = {1000, 1001};
    std::vector<std::vector<MetaSearcher::LocationCADTask>> batch_tasks;
    std::vector<MetaSearcher::LocationCADTask> tasks;
    tasks.push_back({"location_id_1", CLS_DELETING});
    batch_tasks.push_back(tasks);
    // 注意：这里batch_tasks只有一个元素，而keys有两个元素，应该返回EC_BADARGS

    std::vector<std::vector<ErrorCode>> out_batch_results;
    ErrorCode ec = meta_searcher_->BatchCADLocationStatus(request_context_.get(), keys, batch_tasks, out_batch_results);
    EXPECT_EQ(ec, ErrorCode::EC_BADARGS);
}

TEST_F(MetaSearcherTest, TestPrefixMatchMergesSpecsByStorageType) {
    MetaSearcher::KeyVector keys = {50000, 50001, 50002};

    // Location A: NFS with spec "tp0"
    std::vector<LocationSpec> specs_a = {MetaSearcherTestHelper::CreateLocationSpec("tp0", "nfs:///a/tp0")};
    CacheLocationConstPtr loc_a =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs_a);

    // Location B: NFS with spec "tp1" (same storage type, different spec)
    std::vector<LocationSpec> specs_b = {MetaSearcherTestHelper::CreateLocationSpec("tp1", "nfs:///b/tp1")};
    CacheLocationConstPtr loc_b =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs_b);

    // Add location A to all keys
    CacheLocationVector locations_a = {loc_a, loc_a, loc_a};
    std::vector<std::string> out_ids_a;
    ErrorCode ec = BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations_a, out_ids_a);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out_ids_a.size(), 3);

    // Add location B to all keys
    CacheLocationVector locations_b = {loc_b, loc_b, loc_b};
    std::vector<std::string> out_ids_b;
    ec = BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locations_b, out_ids_b);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out_ids_b.size(), 3);

    // Mark all locations as SERVING
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> batch_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<MetaSearcher::LocationUpdateTask> tasks;
        tasks.push_back({out_ids_a[i], CLS_SERVING});
        tasks.push_back({out_ids_b[i], CLS_SERVING});
        batch_tasks.push_back(tasks);
    }
    std::vector<std::vector<ErrorCode>> update_results;
    ec = meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, batch_tasks, update_results);
    ASSERT_EQ(ec, ErrorCode::EC_OK);

    // PrefixMatch should merge specs from all same-type locations
    CacheLocationVector out_locations;
    BlockMask mask;
    ec = meta_searcher_->PrefixMatch(request_context_.get(), keys, mask, out_locations, &policy_);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out_locations.size(), 3);

    for (size_t i = 0; i < out_locations.size(); ++i) {
        const auto &loc = out_locations[i];
        // Both locations are NFS, so specs from both should be merged
        ASSERT_EQ(loc->SpecCount(), 2) << "key index " << i << " should have 2 specs merged from same type";
        EXPECT_EQ(loc->spec_size(), loc->SpecCount()) << "spec_size must equal location_specs count after merge";
        EXPECT_EQ(loc->type(), DataStorageType::DATA_STORAGE_TYPE_NFS);
        for (size_t j = 0; j < loc->SpecCount(); ++j) {
            EXPECT_FALSE(loc->SpecUriString(j).empty());
        }
    }
}

// 副本复制旁路：合并结果的 id 带 "_merged" 后缀、并非持久化 location，不能作复制源
// （BatchAddLocation 按 id 回查会 EC_NOENT）。out_source_candidates 必须给出合并前的
// 真实候选（真实 id），供 ReplicationTrigger 使用。
TEST_F(MetaSearcherTest, TestPrefixMatchSourceCandidatesAreRealNotMerged) {
    MetaSearcher::KeyVector keys = {51000, 51001};
    std::vector<LocationSpec> specs_a = {MetaSearcherTestHelper::CreateLocationSpec("tp0", "nfs:///a/tp0")};
    CacheLocationConstPtr loc_a =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs_a);
    std::vector<LocationSpec> specs_b = {MetaSearcherTestHelper::CreateLocationSpec("tp1", "nfs:///b/tp1")};
    CacheLocationConstPtr loc_b =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs_b);

    std::vector<std::string> out_ids_a;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, {loc_a, loc_a}, out_ids_a));
    std::vector<std::string> out_ids_b;
    ASSERT_EQ(EC_OK,
              BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, {loc_b, loc_b}, out_ids_b));
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> batch_tasks;
    for (size_t i = 0; i < keys.size(); ++i) {
        batch_tasks.push_back({{out_ids_a[i], CLS_SERVING}, {out_ids_b[i], CLS_SERVING}});
    }
    std::vector<std::vector<ErrorCode>> update_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, batch_tasks, update_results));

    CacheLocationVector out_locations;
    LocationsPerKey source_candidates;
    BlockMask mask;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatch(
                  request_context_.get(), keys, mask, out_locations, &policy_, {}, {}, {}, &source_candidates));

    ASSERT_EQ(out_locations.size(), keys.size());
    ASSERT_EQ(source_candidates.size(), keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        // 返回值是合并结果（合成 id）；旁路给的是两个真实候选。
        EXPECT_NE(out_locations[i]->id().find("_merged"), std::string::npos) << "key index " << i;
        ASSERT_EQ(source_candidates[i].size(), 2u) << "key index " << i;
        for (const auto &candidate : source_candidates[i]) {
            ASSERT_TRUE(candidate != nullptr) << "key index " << i;
            EXPECT_FALSE(candidate->id().empty()) << "key index " << i;
            EXPECT_EQ(candidate->id().find("_merged"), std::string::npos) << "source must be a real location";
        }
    }
}

// 副本复制旁路：prefix-match 会丢弃被 mask 的 key、且只返回命中前缀，返回序列与原始 keys
// 并不逐项对齐。out_source_candidates 必须按原始 keys 对齐：被 mask/未命中的 key 为空，
// 命中的 key 落在其原始下标上（否则触发器会把副本建到错误的 block 上）。
TEST_F(MetaSearcherTest, TestPrefixMatchSourceCandidatesAlignToOriginalKeysWithMask) {
    MetaSearcher::KeyVector keys = {52000, 52001, 52002};
    std::vector<std::string> out_ids;
    for (size_t i = 0; i < keys.size(); ++i) {
        std::vector<LocationSpec> specs = {
            MetaSearcherTestHelper::CreateLocationSpec("tp0", "nfs:///loc" + std::to_string(i) + "/tp0")};
        CacheLocationConstPtr loc =
            MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs);
        std::vector<std::string> ids;
        ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), {keys[i]}, {loc}, ids));
        out_ids.push_back(ids[0]);
        std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks = {{{ids[0], CLS_SERVING}}};
        std::vector<std::vector<ErrorCode>> res;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), {keys[i]}, tasks, res));
    }

    // 掩掉下标 0：查询从 52001 开始，命中前缀 {52001, 52002}，返回 2 项。
    BlockMask mask = static_cast<size_t>(1);
    CacheLocationVector out_locations;
    LocationsPerKey source_candidates;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatch(
                  request_context_.get(), keys, mask, out_locations, &policy_, {}, {}, {}, &source_candidates));
    ASSERT_EQ(out_locations.size(), 2u);
    ASSERT_EQ(source_candidates.size(), keys.size());
    EXPECT_TRUE(source_candidates[0].empty()) << "masked key must have no candidates";
    ASSERT_EQ(source_candidates[1].size(), 1u);
    ASSERT_EQ(source_candidates[2].size(), 1u);
    EXPECT_EQ(source_candidates[1][0]->id(), out_ids[1]) << "candidates must align to original key 52001";
    EXPECT_EQ(source_candidates[2][0]->id(), out_ids[2]) << "candidates must align to original key 52002";
}

// 同 storage 两个 location 持完全相同的 spec：合并后仅 winner 贡献 spec，另一个健康全副本
// 不得进入复制源（否则会触发冗余的第 3 副本拷贝）。
TEST_F(MetaSearcherTest, TestPrefixMatchSourceCandidatesExcludeNonContributors) {
    MetaSearcher::KeyVector keys = {53000};
    std::vector<LocationSpec> specs = {MetaSearcherTestHelper::CreateLocationSpec("tp0", "nfs:///full/tp0"),
                                       MetaSearcherTestHelper::CreateLocationSpec("tp1", "nfs:///full/tp1")};
    CacheLocationConstPtr loc_full =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs);
    CacheLocationConstPtr loc_dup =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs);
    std::vector<std::string> ids_full;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, {loc_full}, ids_full));
    std::vector<std::string> ids_dup;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, {loc_dup}, ids_dup));
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks = {
        {{ids_full[0], CLS_SERVING}, {ids_dup[0], CLS_SERVING}}};
    std::vector<std::vector<ErrorCode>> res;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, tasks, res));

    CacheLocationVector out_locations;
    LocationsPerKey source_candidates;
    BlockMask mask;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatch(
                  request_context_.get(), keys, mask, out_locations, &policy_, {}, {}, {}, &source_candidates));
    ASSERT_EQ(source_candidates.size(), keys.size());
    EXPECT_EQ(source_candidates[0].size(), 1u) << "identical-spec replica must not become a replication source";
}

TEST_F(MetaSearcherTest, UnmaskedPrefixKeepsDuplicateKeysAndStopsCollectingSourcesAtFirstMiss) {
    const std::vector<LocationSpec> specs{{"tp0", "nfs:///a"}};
    const auto loc =
        std::make_shared<CacheLocation>("first", CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs);
    CacheLocationMapVector rows{{{"first", loc}}};
    PropertyMapVector properties(1);
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {71}, rows, properties).ec);

    const KeyVector keys{71, 71, 72, 71};
    CacheLocationVector matches;
    LocationsPerKey sources(keys.size(), CacheLocationVector{loc});
    const BlockMask masks[] = {BlockMask{}, BlockMaskOffset{0}, BlockMaskVector(keys.size(), false)};
    for (const auto &mask : masks) {
        ASSERT_EQ(EC_OK,
                  meta_searcher_->PrefixMatch(
                      request_context_.get(), keys, mask, matches, &policy_, {}, {}, {}, &sources));
        ASSERT_EQ(2u, matches.size());
        ASSERT_EQ(keys.size(), sources.size());
        for (size_t i = 0; i < matches.size(); ++i) {
            ASSERT_EQ(1u, sources[i].size());
            EXPECT_EQ("first", sources[i][0]->id());
            EXPECT_EQ(matches[i], sources[i][0]);
        }
        EXPECT_TRUE(sources[2].empty());
        EXPECT_TRUE(sources[3].empty());
    }
}

TEST_F(MetaSearcherTest, CompactReverseWindowRechecksLocationsAfterAMiss) {
    const KeyVector keys{71, 72, 73};
    const auto serving = [](const std::string &id) {
        auto loc = std::make_shared<CacheLocation>(
            id, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, 1, std::vector<LocationSpec>{{"tp0", id}});
        return std::make_pair(id, loc);
    };
    CacheLocationMapVector rows{{serving("first")}, {serving("retry"), serving("fallback")}, {serving("missing")}};
    const auto expected =
        ElementsAre(rows[0].at("first"), rows[1].at("retry"), Pointee(Property(&CacheLocation::HasSpecs, false)));
    // prune 现在携带探测时的 location 快照作为删除期望值，顺序与 location id 一一对应。
    // 排空复制会就地改写源（只换 URI，id 与 create_time 不变），无期望值的 prune 会让
    // 持有旧快照的读取方删掉已采纳新地址的整行。快照必须在 Put 之前取：Put 接受非 const
    // 引用并会把 rows 移走，之后 rows 里的 map 已空。
    const std::vector<std::vector<std::string>> expected_prune_values{{rows[1].at("retry")->ToJsonString()},
                                                                      {rows[2].at("missing")->ToJsonString()},
                                                                      {rows[1].at("fallback")->ToJsonString()}};
    PropertyMapVector properties(keys.size());
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, rows, properties).ec);

    // On the second visit to key 72, "retry" replaces "fallback" as its live location.
    std::map<std::string, int> visits;
    const auto check = [&](const CacheLocation &loc) {
        const int visit = ++visits[loc.id()];
        return loc.id() != "missing" && visit == (loc.id() == "retry" ? 2 : 1);
    };
    MockFunction<SubmitDelReqFunc> prune;
    EXPECT_CALL(prune,
                Call(ElementsAre(72, 73, 72),
                     LocationIdsPerKey{{"retry"}, {"missing"}, {"fallback"}},
                     expected_prune_values,
                     false));
    MetaSearcher searcher(meta_indexer_, check, prune.AsStdFunction());
    CacheLocationVector selected;
    ASSERT_EQ(EC_OK, searcher.ReverseRollSlideWindowMatch(request_context_.get(), keys, 2, selected, &policy_, {}));
    EXPECT_THAT(selected, expected);
}

TEST_F(MetaSearcherTest, TestBatchGetMergesSpecsByStorageType) {
    MetaSearcher::KeyVector keys = {60000, 60001};

    // Key 60000: add 2 locations with different specs but SAME storage type (NFS)
    std::vector<LocationSpec> specs_a = {MetaSearcherTestHelper::CreateLocationSpec("tp0", "nfs:///a/tp0")};
    std::vector<LocationSpec> specs_b = {MetaSearcherTestHelper::CreateLocationSpec("tp1", "nfs:///b/tp1")};
    CacheLocationConstPtr loc_a =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs_a);
    CacheLocationConstPtr loc_b =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, 1, specs_b);

    // Key 60001: add only 1 location
    std::vector<LocationSpec> specs_c = {MetaSearcherTestHelper::CreateLocationSpec("tp0", "mooncake:///c/tp0")};
    CacheLocationConstPtr loc_c =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_MOONCAKE, 1, specs_c);

    // Add loc_a to key 60000, loc_c to key 60001
    {
        CacheLocationVector locs = {loc_a, loc_c};
        std::vector<std::string> out_ids;
        ErrorCode ec = BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, locs, out_ids);
        ASSERT_EQ(ec, ErrorCode::EC_OK);

        std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks;
        for (size_t i = 0; i < keys.size(); ++i) {
            tasks.push_back({{out_ids[i], CLS_SERVING}});
        }
        std::vector<std::vector<ErrorCode>> results;
        ec = meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, tasks, results);
        ASSERT_EQ(ec, ErrorCode::EC_OK);
    }

    // Add loc_b to key 60000 only
    {
        MetaSearcher::KeyVector key_60000 = {60000};
        CacheLocationVector locs = {loc_b};
        std::vector<std::string> out_ids;
        ErrorCode ec = BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), key_60000, locs, out_ids);
        ASSERT_EQ(ec, ErrorCode::EC_OK);

        std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks;
        tasks.push_back({{out_ids[0], CLS_SERVING}});
        std::vector<std::vector<ErrorCode>> results;
        ec = meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), key_60000, tasks, results);
        ASSERT_EQ(ec, ErrorCode::EC_OK);
    }

    auto metrics_registry = std::make_shared<MetricsRegistry>();
    auto collector = std::make_shared<ServiceMetricsCollector>(metrics_registry);
    ASSERT_TRUE(collector->Init());
    SET_METRICS_(collector, meta_searcher, candidate_check_time_us, -1.0);
    SET_METRICS_(collector, meta_searcher, select_merge_time_us, -1.0);
    RequestContext query("batch_get", collector);
    CacheLocationVector out_locations;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(&query, keys, out_locations, &policy_));
    ASSERT_EQ(out_locations.size(), 2u);
    EXPECT_GE(collector->get_meta_searcher_candidate_check_time_us_metrics(), 0.0);
    EXPECT_GE(collector->get_meta_searcher_select_merge_time_us_metrics(), 0.0);

    // Key 60000: both locations are NFS, specs should be merged → 2 specs
    {
        const auto &loc = out_locations[0];
        ASSERT_EQ(loc->SpecCount(), 2);
        EXPECT_EQ(loc->spec_size(), loc->SpecCount()) << "spec_size must equal location_specs count after merge";
        EXPECT_EQ(loc->type(), DataStorageType::DATA_STORAGE_TYPE_NFS);
    }

    // Key 60001: single location → 1 spec
    {
        const auto &loc = out_locations[1];
        ASSERT_EQ(loc->SpecCount(), 1);
        EXPECT_EQ(loc->spec_size(), loc->SpecCount())
            << "spec_size must equal location_specs count for single location";
        EXPECT_EQ(loc->SpecName(0), "tp0");
        EXPECT_EQ(loc->type(), DataStorageType::DATA_STORAGE_TYPE_MOONCAKE);
    }

    const DataStorageType nfs = DataStorageType::DATA_STORAGE_TYPE_NFS;
    const auto make_location = [nfs](const std::string &id, size_t count, const std::vector<LocationSpec> &specs) {
        return std::make_shared<const CacheLocation>(id, CLS_SERVING, nfs, count, specs);
    };
    LocationSpec a("a", "nfs://store/first");
    LocationSpec duplicate_a("a", "nfs://store/later");
    LocationSpec z("z", "nfs://store/z");
    a.set_checksum("11");
    duplicate_a.set_checksum("22");
    z.set_checksum("33");
    auto sorted = std::make_shared<CacheLocation>("sorted", CLS_SERVING, nfs, 2, std::vector<LocationSpec>{a, z});
    sorted->set_cache_key_meta("producer");
    const CacheLocationVector single = {sorted,
                                        make_location("unsorted", 2, {z, a}),
                                        make_location("repeated", 3, {a, duplicate_a, z}),
                                        make_location("count", 1, {a, z}),
                                        make_location("", 2, {a, z}),
                                        sorted};
    const KeyVector single_keys{60002, 60003, 60004, 60005, 60006, 60007};
    CacheLocationMapVector seeds;
    for (const CacheLocationConstPtr &loc : single) {
        seeds.push_back({{loc->id(), loc}});
    }
    const CacheLocationConstPtr other = make_location("other", 1, {LocationSpec("b", "nfs://other/b")});
    ASSERT_TRUE(seeds.back().emplace(other->id(), other).second);
    PropertyMapVector properties(single_keys.size());
    ASSERT_EQ(EC_OK, meta_indexer_->Put(&query, single_keys, seeds, properties).ec);

    NamedStorageWeightedSLPolicy store_policy({{"store", 1}});
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(&query, single_keys, out_locations, &store_policy));
    LocationsPerKey by_backend;
    const std::vector<BackendSelector> selectors{{nfs, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}};
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(&query, single_keys, by_backend, &store_policy, selectors));
    ASSERT_EQ(single.size(), out_locations.size());
    ASSERT_EQ(single.size(), by_backend.size());
    for (size_t i = 0; i < single.size(); ++i) {
        CacheLocationVector selected{out_locations[i]};
        if (single[i]->id().empty()) {
            EXPECT_TRUE(by_backend[i].empty());
        } else {
            ASSERT_EQ(1u, by_backend[i].size());
            selected.push_back(by_backend[i].front());
        }
        for (const CacheLocationConstPtr &loc : selected) {
            ASSERT_TRUE(loc);
            if (single[i] == sorted) {
                EXPECT_EQ(sorted, loc);
                continue;
            }
            EXPECT_NE(single[i], loc);
            EXPECT_EQ(single[i]->id() + "_merged", loc->id());
            EXPECT_EQ(CLS_SERVING, loc->status());
            EXPECT_EQ(nfs, loc->type());
            EXPECT_EQ(2u, loc->spec_size());
            ASSERT_EQ(2u, loc->SpecCount());
            const LocationSpec *expected[] = {&a, &z};
            for (size_t j = 0; j < 2; ++j) {
                EXPECT_EQ(expected[j]->name(), loc->SpecName(j));
                EXPECT_EQ(expected[j]->uri(), loc->SpecUriString(j));
                EXPECT_EQ(expected[j]->has_checksum(), loc->HasSpecChecksum(j));
                EXPECT_EQ(expected[j]->checksum(), loc->SpecChecksum(j));
            }
        }
    }
    EXPECT_EQ("z", single[1]->SpecName(0));
    EXPECT_EQ(3u, single[2]->SpecCount());
    EXPECT_EQ(1u, single[3]->spec_size());

    ASSERT_EQ(
        EC_OK,
        meta_searcher_->BatchGetBestLocation(&query, {single_keys.front()}, out_locations, &store_policy, {"missing"}));
    ASSERT_THAT(out_locations, ElementsAre(Pointee(Property(&CacheLocation::SpecCount, sorted->spec_size()))));
    EXPECT_TRUE(out_locations.front()->cache_key_meta().empty());
    EXPECT_EQ("producer", sorted->cache_key_meta());
}

TEST_F(MetaSearcherTest, PrefixPreclassifiesOnlyServingLocationsInTheMetadataPrefix) {
    const auto make_location = [](const char *id, CacheLocationStatus status) {
        return std::make_shared<CacheLocation>(id,
                                               status,
                                               DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                               1,
                                               std::vector<LocationSpec>{{"tp0", "pace://storage/location"}});
    };
    const KeyVector keys{62890, 62891, 62892};
    const auto serving = make_location("serving", CLS_SERVING);
    const auto writing = make_location("writing", CLS_WRITING);
    const auto tail = make_location("tail", CLS_SERVING);
    CacheLocationMapVector maps{{{"serving", serving}, {"writing", writing}}, {{"tail", tail}}};
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {keys.front(), keys.back()}, maps, properties).ec);

    StaticWeightSLPolicy policy;
    std::vector<std::string> classified;
    policy.SetClassifyDrainingBatchFunc([&classified](const auto &locations, auto &flags) {
        for (const auto *location : locations) {
            classified.push_back(location->id());
            flags.emplace_back(location->SpecCount(), false);
        }
    });
    CacheLocationVector matches;
    ASSERT_EQ(EC_OK, meta_searcher_->PrefixMatch(request_context_.get(), keys, BlockMask{}, matches, &policy));
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ("serving", matches.front()->id());
    EXPECT_THAT(classified, ElementsAre("serving"));
}

TEST_F(MetaSearcherTest, ReadSelectionPrefersNormalPerSpecAndRetainsDrainingOnlySpecs) {
    StaticWeightSLPolicy policy;
    policy.SetIsDrainingLocationFunc([](const CacheLocation &location, std::vector<bool> *flags) {
        bool any = false;
        if (flags != nullptr) {
            flags->assign(location.SpecCount(), false);
        }
        std::string scratch;
        for (size_t i = 0; i < location.SpecCount(); ++i) {
            const bool draining = location.SpecUriView(i, scratch).find("old") != std::string_view::npos;
            if (flags != nullptr) {
                (*flags)[i] = draining;
            }
            any = any || draining;
        }
        return any;
    });
    const auto replica = [](const std::string &id, const std::vector<LocationSpec> &specs) {
        return std::make_shared<CacheLocation>(
            id, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, specs.size(), specs);
    };
    // Neither location is wholly normal. The merge must prefer a normal URI
    // independently for tp0/tp1, but retain tp2 which only exists on the old node.
    auto a = replica("a",
                     {LocationSpec("tp0", "pace://storage/old0"),
                      LocationSpec("tp1", "pace://storage/new1"),
                      LocationSpec("tp2", "pace://storage/old2")});
    auto b = replica("b", {LocationSpec("tp0", "pace://storage/new0"), LocationSpec("tp1", "pace://storage/old1")});
    a->set_cache_key_meta("same-meta");
    b->set_cache_key_meta("same-meta");
    const KeyVector keys{62900, 62901};
    CacheLocationMapVector maps{{{"a", a}, {"b", b}}, {{"a", a}}};
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, maps, properties).ec);
    const auto check = [&](const CacheLocationConstPtr &location, bool fallback) {
        ASSERT_TRUE(location);
        std::vector<LocationSpec> specs;
        for (size_t i = 0; i < location->SpecCount(); ++i)
            specs.push_back(location->CopyLocationSpec(i));
        ASSERT_EQ(3u, specs.size());
        EXPECT_EQ(fallback ? "pace://storage/old0" : "pace://storage/new0", specs[0].uri());
        EXPECT_EQ("pace://storage/new1", specs[1].uri());
        EXPECT_EQ("pace://storage/old2", specs[2].uri());
        EXPECT_EQ("same-meta", location->cache_key_meta());
    };
    for (int i = 0; i < 20; ++i) {
        CacheLocationVector ordinary;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), keys, ordinary, &policy));
        ASSERT_EQ(2u, ordinary.size());
        check(ordinary[0], false);
        check(ordinary[1], true);
        LocationsPerKey by_backend;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(),
                                                                keys,
                                                                by_backend,
                                                                &policy,
                                                                {{DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                                  LocationSelectStrategy::LSS_WEIGHTED_RANDOM}}));
        ASSERT_EQ(2u, by_backend.size());
        ASSERT_EQ(1u, by_backend[0].size());
        ASSERT_EQ(1u, by_backend[1].size());
        check(by_backend[0][0], false);
        check(by_backend[1][0], true);
    }
}

TEST_F(MetaSearcherTest, MergedSpecsPreferWinnerThenStableReplicaAndReportOnlyContributingMetadata) {
    class WinnerPolicy : public StaticWeightSLPolicy {
        uint32_t GetWeight(const CacheLocation &replica) const override { return replica.id() == "winner" ? 1 : 0; }
    } policy;

    const auto replica = [](const std::string &id, std::string_view meta, const std::vector<std::string> &names) {
        std::vector<LocationSpec> specs;
        for (const auto &name : names) {
            specs.emplace_back(name, "nfs://storage/" + id + "/" + name);
        }
        auto location = std::make_shared<CacheLocation>(
            id, CLS_SERVING, DataStorageType::DATA_STORAGE_TYPE_NFS, names.size(), specs);
        location->set_cache_key_meta(meta);
        return location;
    };
    const MetaSearcher::KeyVector keys{62000, 62001, 62002, 62003};
    CacheLocationMapVector maps(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        // Two insertion orders for each pair of matching/conflicting contributors.
        CacheLocationVector replicas{replica("winner", "P", {"tp0"}),
                                     replica("a", i < 2 ? "P" : "D", {"tp0", "tp1"}),
                                     replica("b", "other", {"tp0", "tp1", "tp2"})};
        if (i % 2 != 0) {
            std::reverse(replicas.begin(), replicas.end());
        }
        for (const auto &location : replicas) {
            maps[i].emplace(location->id(), location);
        }
    }
    PropertyMapVector properties;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys, maps, properties).ec);

    const auto check = [&](const std::vector<std::string> &requested, const std::vector<std::string> &expected_metas) {
        CacheLocationVector result;
        ASSERT_EQ(EC_OK,
                  meta_searcher_->BatchGetBestLocation(request_context_.get(), keys, result, &policy, requested));
        ASSERT_EQ(keys.size(), result.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            SCOPED_TRACE(keys[i]);
            ASSERT_TRUE(result[i]);
            ASSERT_EQ(3u, result[i]->SpecCount());
            EXPECT_EQ("nfs://storage/winner/tp0", result[i]->SpecUriString(0));
            EXPECT_EQ("nfs://storage/a/tp1", result[i]->SpecUriString(1));
            EXPECT_EQ("nfs://storage/b/tp2", result[i]->SpecUriString(2));
            EXPECT_EQ(expected_metas[i], result[i]->cache_key_meta());
        }
    };
    check({"tp0"}, {"P", "P", "P", "P"});
    check({"tp1"}, {"P", "P", "D", "D"});
    check({"tp0", "tp1"}, {"P", "P", "", ""});
    check({}, {"", "", "", ""});
}

TEST_F(MetaSearcherTest, BatchMissesShareAnEmptyLocationWithinEachRequest) {
    CacheLocationVector first;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), {1, 2, 3}, first, &policy_));
    ASSERT_EQ(3u, first.size());
    ASSERT_NE(nullptr, first[0]);
    EXPECT_FALSE(first[0]->HasSpecs());
    EXPECT_EQ(first[0], first[1]);
    EXPECT_EQ(first[0], first[2]);

    CacheLocationVector second;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), {1}, second, &policy_));
    ASSERT_EQ(1u, second.size());
    ASSERT_NE(nullptr, second[0]);
    EXPECT_NE(first[0], second[0]);
}

// Specs merged from distinct locations keep their own independent checksum.
TEST_F(MetaSearcherTest, TestBatchGetBestLocationPreservesPerSpecChecksums) {
    MetaSearcher::KeyVector keys = {61000};
    std::vector<LocationSpec> specs_a = {LocationSpec("tp0", "nfs:///a/tp0"), LocationSpec("shared", "nfs:///a/s")};
    std::vector<LocationSpec> specs_b = {LocationSpec("tp1", "nfs:///b/tp1"), LocationSpec("shared", "nfs:///b/s")};
    CacheLocationConstPtr loc_a =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, specs_a.size(), specs_a);
    CacheLocationConstPtr loc_b =
        MetaSearcherTestHelper::CreateCacheLocation(DataStorageType::DATA_STORAGE_TYPE_NFS, specs_b.size(), specs_b);

    const std::string kTp0Checksum = "0x0123456789ABCDEF";
    const std::string kTp1Checksum = "-17";

    std::vector<std::string> out_ids_a;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, {loc_a}, out_ids_a));
    std::vector<std::string> out_ids_b;
    ASSERT_EQ(EC_OK, BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), keys, {loc_b}, out_ids_b));
    ASSERT_EQ(1u, out_ids_a.size());
    ASSERT_EQ(1u, out_ids_b.size());

    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks{
        {{out_ids_a[0], CLS_SERVING, {{"tp0", kTp0Checksum}, {"shared", "101"}}},
         {out_ids_b[0], CLS_SERVING, {{"tp1", kTp1Checksum}, {"shared", "202"}}}},
    };
    std::vector<std::vector<ErrorCode>> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, tasks, results));

    // Select the second candidate to verify that both the URI and checksum follow the winner.
    class SelectSecondPolicy : public StaticWeightSLPolicy {
    public:
        CacheLocationConstPtr SelectForMatch(CacheLocationValueView locations,
                                             CheckLocDataExistFunc,
                                             std::vector<std::string> &) const override {
            EXPECT_EQ(2u, locations.size());
            return locations.size() == 2 ? locations.begin()[1] : nullptr;
        }
    } policy;
    CacheLocationVector out_locations;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetBestLocation(request_context_.get(), keys, out_locations, &policy));
    ASSERT_EQ(1u, out_locations.size());
    LocationsPerKey by_backend;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(),
                  keys,
                  by_backend,
                  &policy,
                  {{DataStorageType::DATA_STORAGE_TYPE_NFS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM}}));
    ASSERT_EQ(1u, by_backend.size());
    ASSERT_EQ(1u, by_backend[0].size());
    for (const CacheLocationConstPtr &loc : {out_locations.front(), by_backend[0].front()}) {
        ASSERT_TRUE(loc);
        const bool winner_is_a = loc->id() == out_ids_a[0] + "_merged";
        ASSERT_TRUE(winner_is_a || loc->id() == out_ids_b[0] + "_merged");
        ASSERT_EQ(3u, loc->SpecCount());
        EXPECT_EQ(loc->SpecCount(), loc->spec_size());
        EXPECT_EQ("shared", loc->SpecName(0));
        EXPECT_EQ(winner_is_a ? "nfs:///a/s" : "nfs:///b/s", loc->SpecUriString(0));
        EXPECT_EQ(winner_is_a ? "101" : "202", loc->SpecChecksum(0));
        EXPECT_EQ("tp0", loc->SpecName(1));
        EXPECT_EQ(kTp0Checksum, loc->SpecChecksum(1));
        EXPECT_EQ("tp1", loc->SpecName(2));
        EXPECT_EQ(kTp1Checksum, loc->SpecChecksum(2));
    }
}

TEST_F(MetaSearcherTest, TestBatchGetBestLocationByBackendPreservesPerSpecChecksums) {
    MetaSearcher::KeyVector keys = {61100};
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> upserts = {
        {
            {"kvs#event_report_l2#mem#peer_a:8080",
             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
             CLS_SERVING,
             {
                 LocationSpec("tp0", "event_report://peer_a:8080/tp0"),
                 LocationSpec("tp1", "event_report://peer_a:8080/tp1"),
             }},
        },
    };
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, upserts, per_key_ec));

    // Attach distinct checksums to both specs via the update path.
    std::vector<CacheLocationMap> loc_maps;
    BlockMask empty_mask;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), keys, empty_mask, loc_maps));
    ASSERT_EQ(loc_maps.size(), 1u);
    ASSERT_EQ(loc_maps[0].size(), 1u);
    const std::string kTp0Checksum = "0x77AA55BB11CC33DD";
    const std::string kTp1Checksum = "-99";
    std::vector<MetaSearcher::LocationUpdateTask> per_key_tasks;
    for (const auto &[id, _loc] : loc_maps[0]) {
        per_key_tasks.push_back({id, CLS_SERVING, {{"tp0", kTp0Checksum}, {"tp1", kTp1Checksum}}});
    }
    std::vector<std::vector<MetaSearcher::LocationUpdateTask>> update_tasks{per_key_tasks};
    std::vector<std::vector<ErrorCode>> update_results;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), keys, update_tasks, update_results));

    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
    };
    LocationsPerKey out;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors));
    ASSERT_EQ(out.size(), 1u);
    ASSERT_FALSE(out[0].empty());
    ASSERT_EQ(out[0].front()->SpecCount(), 2u);
    EXPECT_EQ(out[0].front()->SpecChecksum(0), kTp0Checksum);
    EXPECT_TRUE(out[0].front()->HasSpecChecksum(0));
    EXPECT_EQ(out[0].front()->SpecChecksum(1), kTp1Checksum);
    EXPECT_TRUE(out[0].front()->HasSpecChecksum(1));
}

// ============================================================
// BatchGetBestLocationByBackend tests
// ============================================================

// Setup 5 keys across 3 event report peers + 1 Tair peer:
//   key 80000: event report peer_a, peer_b    + tair host_t
//   key 80001: event report peer_a, peer_b    + tair host_t
//   key 80002: event report peer_b            + tair host_t
//   key 80003: event report peer_a, peer_b    + tair host_t
//   key 80004: (no event report)              + tair host_t
//
// PREFIX (from key[0]): peer_a covers [80000,80001] then misses 80002 → prefix len 2
//                       peer_b covers [80000,80001,80002,80003] → prefix len 4  → winner = peer_b
// COVERAGE: peer_b covers 4 keys (80000-80003), peer_a covers 3 → winner = peer_b

class BatchGetBestLocationByBackendTest : public MetaSearcherTest {
protected:
    void AddServingLocations(const MetaSearcher::KeyVector &keys, DataStorageType type, const std::string &uri) {
        for (int64_t key : keys) {
            auto location = MetaSearcherTestHelper::CreateCacheLocation(
                type, 1, {MetaSearcherTestHelper::CreateLocationSpec("tp0", uri)});
            std::vector<std::string> out_ids;
            ASSERT_EQ(
                ErrorCode::EC_OK,
                BatchAddLocationForTest(meta_searcher_.get(), request_context_.get(), {key}, {location}, out_ids));
            std::vector<std::vector<MetaSearcher::LocationUpdateTask>> tasks = {{{out_ids[0], CLS_SERVING}}};
            std::vector<std::vector<ErrorCode>> results;
            ASSERT_EQ(ErrorCode::EC_OK,
                      meta_searcher_->BatchUpdateLocationStatus(request_context_.get(), {key}, tasks, results));
        }
    }

    void AddTairLocations(const MetaSearcher::KeyVector &keys) {
        AddServingLocations(keys, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "tair://host_t:6379/tp0");
    }

    void AddRequestedSpecMatrixEventReportPeer() {
        // The requested spec is deliberately the second spec in the first
        // and third locations. The middle key has the same reporter but only
        // a different spec, forming a requested-spec gap.
        std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> upserts = {
            {
                {"kvs#event_report_l2#mem#matrix_peer:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {
                     LocationSpec("full_0", "event_report://other_peer:8080/mem"),
                     LocationSpec("linear_1", "event_report://matrix_peer:8080/mem"),
                 }},
            },
            {
                {"kvs#event_report_l2#mem#matrix_peer:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("full_0", "event_report://matrix_peer:8080/mem")}},
            },
            {
                {"kvs#event_report_l2#mem#matrix_peer:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {
                     LocationSpec("full_0", "event_report://other_peer:8080/mem"),
                     LocationSpec("linear_1", "event_report://matrix_peer:8080/mem"),
                 }},
            },
        };
        std::vector<ErrorCode> per_key_ec;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher_->BatchMergeLocationSpecs(
                      request_context_.get(), {82000, 82001, 82002}, upserts, per_key_ec));
        ASSERT_EQ(3u, per_key_ec.size());
        EXPECT_TRUE(std::all_of(per_key_ec.begin(), per_key_ec.end(), [](ErrorCode ec) { return ec == EC_OK; }));
    }

    void AddSpecFilteredEventReportPeers() {
        // full_peer has better raw coverage, but none of its locations match
        // linear_1. linear_peer must therefore win after requested-spec
        // filtering for both cross-key selection strategies.
        std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> upserts = {
            {
                {"kvs#event_report_l2#mem#full_peer:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("full_0", "event_report://full_peer:8080/mem")}},
                {"kvs#event_report_l2#mem#linear_peer:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("linear_1", "event_report://linear_peer:8080/mem")}},
            },
            {
                {"kvs#event_report_l2#mem#full_peer:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("full_0", "event_report://full_peer:8080/mem")}},
            },
        };
        std::vector<ErrorCode> per_key_ec;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {81000, 81001}, upserts, per_key_ec));
        ASSERT_EQ(2u, per_key_ec.size());
        EXPECT_EQ(ErrorCode::EC_OK, per_key_ec[0]);
        EXPECT_EQ(ErrorCode::EC_OK, per_key_ec[1]);
    }

    void SetUp() override {
        MetaSearcherTest::SetUp();
        recording_backend_ = ReplaceWithRecordingGetLocationsBackend();

        // event report locations
        std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> er_upserts = {
            // key 80000: peer_a + peer_b
            {
                {"kvs#event_report_l2#mem#peer_a:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("tp0", "event_report://peer_a:8080/tp0")}},
                {"kvs#event_report_l2#mem#peer_b:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("tp0", "event_report://peer_b:8080/tp0")}},
            },
            // key 80001: peer_a + peer_b
            {
                {"kvs#event_report_l2#mem#peer_a:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("tp0", "event_report://peer_a:8080/tp0")}},
                {"kvs#event_report_l2#mem#peer_b:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("tp0", "event_report://peer_b:8080/tp0")}},
            },
            // key 80002: peer_b only
            {
                {"kvs#event_report_l2#mem#peer_b:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("tp0", "event_report://peer_b:8080/tp0")}},
            },
            // key 80003: peer_a + peer_b
            {
                {"kvs#event_report_l2#mem#peer_a:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("tp0", "event_report://peer_a:8080/tp0")}},
                {"kvs#event_report_l2#mem#peer_b:8080",
                 DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                 CLS_SERVING,
                 {LocationSpec("tp0", "event_report://peer_b:8080/tp0")}},
            },
        };
        std::vector<ErrorCode> per_key_ec;
        ErrorCode ec = meta_searcher_->BatchMergeLocationSpecs(
            request_context_.get(), {80000, 80001, 80002, 80003}, er_upserts, per_key_ec);
        ASSERT_EQ(ec, ErrorCode::EC_OK);

        // Tair locations for all 5 keys
        AddTairLocations({80000, 80001, 80002, 80003, 80004});
        recording_backend_->ResetReadLog();
    }

    RecordingGetLocationsBackend *recording_backend_ = nullptr;
};

TEST_F(BatchGetBestLocationByBackendTest, EventReportPrefixStrategy) {
    MetaSearcher::KeyVector keys = {80000, 80001, 80002, 80003, 80004};
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 5);

    // peer_b covers the longest prefix: keys 80000-80003 (4 keys).
    // peer_a only covers 80000-80001 (2 keys, breaks at 80002).
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_EQ(out[i].size(), 1) << "key index " << i << " should have 1 event report location";
        EXPECT_EQ(out[i][0]->type(), DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        // URI should contain peer_b
        EXPECT_NE(out[i][0]->SpecUriString(0).find("peer_b"), std::string::npos)
            << "key index " << i << " should be served by peer_b";
    }
    // key 80004 has no event report location
    EXPECT_TRUE(out[4].empty());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportCoverageStrategy) {
    MetaSearcher::KeyVector keys = {80000, 80001, 80002, 80003, 80004};
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 5);

    // peer_b covers 4 keys (80000-80003), peer_a covers 3 → winner = peer_b
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_EQ(out[i].size(), 1) << "key index " << i;
        EXPECT_NE(out[i][0]->SpecUriString(0).find("peer_b"), std::string::npos);
    }
    EXPECT_TRUE(out[4].empty());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportPrefixComposesWithTairBaseHits) {
    const MetaSearcher::KeyVector keys = {80004, 80000, 80001};
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };

    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors));

    ASSERT_EQ(keys.size(), out.size());
    ASSERT_EQ(1u, out[0].size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, out[0][0]->type());
    for (size_t key_index = 1; key_index < keys.size(); ++key_index) {
        ASSERT_EQ(2u, out[key_index].size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, out[key_index][0]->type());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, out[key_index][1]->type());
        EXPECT_NE(out[key_index][1]->SpecUriString(0).find("peer_a"), std::string::npos);
    }
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportPrefixComposesWithIndependentBackendsInEitherSelectorOrder) {
    AddServingLocations(
        {80004}, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, "tair://host_s/tp0?size=1&media_type=5");
    AddServingLocations(
        {80004}, DataStorageType::DATA_STORAGE_TYPE_HF3FS, "hf3fs:///tmp/base-hit?offset=0&length=1&size=1");

    const MetaSearcher::KeyVector keys = {80004, 80000, 80001};
    for (const DataStorageType base_type :
         {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, DataStorageType::DATA_STORAGE_TYPE_HF3FS}) {
        const std::vector<std::vector<BackendSelector>> selector_orders = {
            {
                {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
                {base_type, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
            },
            {
                {base_type, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
                {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
            },
        };
        for (const auto &selectors : selector_orders) {
            LocationsPerKey out;
            ASSERT_EQ(
                ErrorCode::EC_OK,
                meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors));

            ASSERT_EQ(keys.size(), out.size());
            ASSERT_EQ(1u, out[0].size());
            EXPECT_EQ(base_type, out[0][0]->type());
            for (size_t key_index = 1; key_index < keys.size(); ++key_index) {
                ASSERT_EQ(1u, out[key_index].size());
                EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, out[key_index][0]->type());
                EXPECT_NE(out[key_index][0]->SpecUriString(0).find("peer_a"), std::string::npos);
            }
        }
    }
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportPrefixDoesNotCountSpecFilteredLocationAsBaseHit) {
    AddRequestedSpecMatrixEventReportPeer();
    AddTairLocations({82000, 82001, 82002});

    const MetaSearcher::KeyVector keys = {82000, 82001, 82002};
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };
    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(), keys, out, &policy_, selectors, {"linear_1", "linear_1", "linear_1"}));

    ASSERT_EQ(keys.size(), out.size());
    ASSERT_EQ(1u, out[0].size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, out[0][0]->type());
    EXPECT_EQ(1u, MetaSearcherTestHelper::SpecUris(*out[0][0]).count("linear_1"));
    EXPECT_TRUE(out[1].empty());
    EXPECT_TRUE(out[2].empty());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportPrefixPreservesV6DHitsBeforeUnfillableGap) {
    const MetaSearcher::KeyVector keys = {80000, 85000, 80001};
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };

    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors));

    ASSERT_EQ(keys.size(), out.size());
    ASSERT_EQ(2u, out[0].size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, out[0][0]->type());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, out[0][1]->type());
    EXPECT_NE(out[0][1]->SpecUriString(0).find("peer_a"), std::string::npos);
    EXPECT_TRUE(out[1].empty());
    ASSERT_EQ(1u, out[2].size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, out[2][0]->type());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportCoverageMaximizesHitsBeyondTairBase) {
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> upserts = {
        {
            {"kvs#event_report_l2#mem#peer_a:8080",
             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
             CLS_SERVING,
             {LocationSpec("tp0", "event_report://peer_a:8080/tp0")}},
        },
        {
            {"kvs#event_report_l2#mem#peer_a:8080",
             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
             CLS_SERVING,
             {LocationSpec("tp0", "event_report://peer_a:8080/tp0")}},
        },
        {
            {"kvs#event_report_l2#mem#peer_a:8080",
             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
             CLS_SERVING,
             {LocationSpec("tp0", "event_report://peer_a:8080/tp0")}},
            {"kvs#event_report_l2#mem#peer_b:8080",
             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
             CLS_SERVING,
             {LocationSpec("tp0", "event_report://peer_b:8080/tp0")}},
        },
        {
            {"kvs#event_report_l2#mem#peer_b:8080",
             DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
             CLS_SERVING,
             {LocationSpec("tp0", "event_report://peer_b:8080/tp0")}},
        },
    };
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(
                  request_context_.get(), {84000, 84001, 84002, 84003}, upserts, per_key_ec));
    AddTairLocations({84000, 84001, 84002});

    const MetaSearcher::KeyVector keys = {84000, 84001, 84002, 84003};
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };
    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors));

    ASSERT_EQ(keys.size(), out.size());
    ASSERT_EQ(1u, out[0].size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, out[0][0]->type());
    ASSERT_EQ(1u, out[1].size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, out[1][0]->type());
    ASSERT_EQ(2u, out[2].size());
    EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, out[2][0]->type());
    EXPECT_NE(out[2][1]->SpecUriString(0).find("peer_b"), std::string::npos);
    ASSERT_EQ(1u, out[3].size());
    EXPECT_NE(out[3][0]->SpecUriString(0).find("peer_b"), std::string::npos);
}

TEST_F(BatchGetBestLocationByBackendTest, BlockMaskSkipsMetadataReadsAndPreservesOutputPositions) {
    const MetaSearcher::KeyVector keys = {80000, 80001, 80002, 80003, 80004};
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };
    const BlockMask mask = BlockMaskVector{true, false, true, false, true};

    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(), keys, out, &policy_, selectors, {}, mask));

    ASSERT_EQ(keys.size(), out.size());
    EXPECT_TRUE(out[0].empty());
    ASSERT_EQ(2u, out[1].size());
    EXPECT_TRUE(out[2].empty());
    ASSERT_EQ(2u, out[3].size());
    EXPECT_TRUE(out[4].empty());

    const auto batches = recording_backend_->RequestedKeyBatches();
    ASSERT_EQ(1u, batches.size());
    EXPECT_EQ((MetaSearcher::KeyVector{80001, 80003}), batches[0]);
}

TEST_F(BatchGetBestLocationByBackendTest, FullyMaskedRequestAvoidsMetadataBackend) {
    const MetaSearcher::KeyVector keys = {80000, 80001, 80002, 80003, 80004};
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };
    const BlockMask mask = BlockMaskOffset{keys.size()};

    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(), keys, out, &policy_, selectors, {}, mask));

    ASSERT_EQ(keys.size(), out.size());
    for (const auto &locations : out) {
        EXPECT_TRUE(locations.empty());
    }
    EXPECT_TRUE(recording_backend_->RequestedKeyBatches().empty());
}

TEST_F(BatchGetBestLocationByBackendTest, InvalidBlockMaskFailsBeforeMetadataRead) {
    const MetaSearcher::KeyVector keys = {80000, 80001, 80002};
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };

    for (const BlockMask &mask : std::vector<BlockMask>{
             BlockMaskOffset{keys.size() + 1},
             BlockMaskVector{true, false},
         }) {
        LocationsPerKey out;
        EXPECT_EQ(ErrorCode::EC_BADARGS,
                  meta_searcher_->BatchGetBestLocationByBackend(
                      request_context_.get(), keys, out, &policy_, selectors, {}, mask));
        ASSERT_EQ(keys.size(), out.size());
        for (const auto &locations : out) {
            EXPECT_TRUE(locations.empty());
        }
    }
    EXPECT_TRUE(recording_backend_->RequestedKeyBatches().empty());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportPrefixTieBreaksByPeerAddress) {
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };
    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(), {80000, 80001}, out, &policy_, selectors));

    ASSERT_EQ(2u, out.size());
    for (const auto &locations : out) {
        ASSERT_EQ(1u, locations.size());
        EXPECT_NE(locations[0]->SpecUriString(0).find("peer_a"), std::string::npos);
    }
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportCoverageTieBreaksByPeerAddress) {
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
    };
    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(), {80000, 80001}, out, &policy_, selectors));

    ASSERT_EQ(2u, out.size());
    for (const auto &locations : out) {
        ASSERT_EQ(1u, locations.size());
        EXPECT_NE(locations[0]->SpecUriString(0).find("peer_a"), std::string::npos);
    }
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportPrefixFiltersRequestedSpecBeforePeerSelection) {
    AddSpecFilteredEventReportPeers();
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };
    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(), {81000, 81001}, out, &policy_, selectors, {"linear_1", "linear_1"}));

    ASSERT_EQ(2u, out.size());
    ASSERT_EQ(1u, out[0].size());
    ASSERT_EQ(1u, out[0][0]->SpecCount());
    EXPECT_EQ("linear_1", out[0][0]->SpecName(0));
    EXPECT_NE(std::string::npos, out[0][0]->SpecUriString(0).find("linear_peer"));
    EXPECT_TRUE(out[1].empty());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportCoverageFiltersRequestedSpecBeforePeerSelection) {
    AddSpecFilteredEventReportPeers();
    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
    };
    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(), {81000, 81001}, out, &policy_, selectors, {"linear_1", "linear_1"}));

    ASSERT_EQ(2u, out.size());
    ASSERT_EQ(1u, out[0].size());
    ASSERT_EQ(1u, out[0][0]->SpecCount());
    EXPECT_EQ("linear_1", out[0][0]->SpecName(0));
    EXPECT_NE(std::string::npos, out[0][0]->SpecUriString(0).find("linear_peer"));
    EXPECT_TRUE(out[1].empty());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportUnknownRequestedSpecReturnsNoCandidate) {
    AddSpecFilteredEventReportPeers();
    for (const auto strategy : {LocationSelectStrategy::LSS_V6D_PREFIX, LocationSelectStrategy::LSS_V6D_COVERAGE}) {
        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, strategy},
        };
        LocationsPerKey out;
        ASSERT_EQ(
            ErrorCode::EC_OK,
            meta_searcher_->BatchGetBestLocationByBackend(
                request_context_.get(), {81000, 81001}, out, &policy_, selectors, {"missing_spec", "missing_spec"}));
        ASSERT_EQ(2u, out.size());
        EXPECT_TRUE(out[0].empty());
        EXPECT_TRUE(out[1].empty());
    }
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportRequestedSpecUsesMatchingNonFirstSpecUri) {
    AddRequestedSpecMatrixEventReportPeer();
    for (const auto strategy : {LocationSelectStrategy::LSS_V6D_PREFIX, LocationSelectStrategy::LSS_V6D_COVERAGE}) {
        const std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, strategy},
        };
        LocationsPerKey out;
        ASSERT_EQ(ErrorCode::EC_OK,
                  meta_searcher_->BatchGetBestLocationByBackend(
                      request_context_.get(), {82000}, out, &policy_, selectors, {"linear_1"}));
        ASSERT_EQ(1u, out.size());
        ASSERT_EQ(1u, out[0].size());
        ASSERT_EQ(2u, out[0][0]->SpecCount());
        const size_t linear_index = out[0][0]->SpecName(0) == "linear_1" ? 0 : 1;
        ASSERT_EQ("linear_1", out[0][0]->SpecName(linear_index));
        EXPECT_NE(std::string::npos, out[0][0]->SpecUriString(linear_index).find("matrix_peer"));
    }
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportRequestedSpecGapStopsPrefixButNotCoverage) {
    AddRequestedSpecMatrixEventReportPeer();
    const MetaSearcher::KeyVector keys = {82000, 82001, 82002};

    LocationsPerKey prefix_out;
    const std::vector<BackendSelector> prefix_selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(),
                                                            keys,
                                                            prefix_out,
                                                            &policy_,
                                                            prefix_selectors,
                                                            {"linear_1", "linear_1", "linear_1"}));
    ASSERT_EQ(3u, prefix_out.size());
    ASSERT_EQ(1u, prefix_out[0].size());
    EXPECT_TRUE(prefix_out[1].empty());
    EXPECT_TRUE(prefix_out[2].empty());

    LocationsPerKey coverage_out;
    const std::vector<BackendSelector> coverage_selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
    };
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(),
                                                            keys,
                                                            coverage_out,
                                                            &policy_,
                                                            coverage_selectors,
                                                            {"linear_1", "linear_1", "linear_1"}));
    ASSERT_EQ(3u, coverage_out.size());
    ASSERT_EQ(1u, coverage_out[0].size());
    EXPECT_TRUE(coverage_out[1].empty());
    ASSERT_EQ(1u, coverage_out[2].size());
}

TEST_F(BatchGetBestLocationByBackendTest, EventReportCoverageCountsRepeatedKeysByPerKeySpec) {
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> upserts = {{
        {"kvs#event_report_l2#mem#peer_a:8080",
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CLS_SERVING,
         {
             LocationSpec("linear_1", "event_report://peer_a:8080/mem"),
             LocationSpec("linear_3", "event_report://peer_a:8080/mem"),
         }},
        {"kvs#event_report_l2#mem#peer_b:8080",
         DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
         CLS_SERVING,
         {LocationSpec("linear_2", "event_report://peer_b:8080/mem")}},
    }};
    std::vector<ErrorCode> per_key_ec;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {83000}, upserts, per_key_ec));

    const std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
    };
    LocationsPerKey out;
    ASSERT_EQ(ErrorCode::EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(),
                                                            {83000, 83000, 83000},
                                                            out,
                                                            &policy_,
                                                            selectors,
                                                            {"linear_1", "linear_2", "linear_3"}));
    ASSERT_EQ(3u, out.size());
    ASSERT_EQ(1u, out[0].size());
    EXPECT_TRUE(out[1].empty());
    ASSERT_EQ(1u, out[2].size());
    EXPECT_NE(std::string::npos, out[0][0]->SpecUriString(0).find("peer_a"));
    EXPECT_NE(std::string::npos, out[2][0]->SpecUriString(0).find("peer_a"));
}

TEST_F(BatchGetBestLocationByBackendTest, PrefixStopsAtGap) {
    // key 80002 has only peer_b, not peer_a.
    // If we query keys in order [80000, 80002, 80003]:
    //   peer_a: covers 80000, then misses 80002 → prefix = 1
    //   peer_b: covers 80000, 80002, 80003 → prefix = 3  → winner = peer_b
    MetaSearcher::KeyVector keys = {80000, 80002, 80003};
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 3);
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_EQ(out[i].size(), 1);
        EXPECT_NE(out[i][0]->SpecUriString(0).find("peer_b"), std::string::npos);
    }
}

TEST_F(BatchGetBestLocationByBackendTest, PrefixStopsWhenNoEventReport) {
    // key 80004 has no event report. If it's the first key, PREFIX should stop immediately.
    MetaSearcher::KeyVector keys = {80004, 80000, 80001};
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 3);
    // All empty because first key has no event report, PREFIX stops
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_TRUE(out[i].empty()) << "key index " << i << " should be empty";
    }
}

TEST_F(BatchGetBestLocationByBackendTest, CoverageSkipsGap) {
    // COVERAGE skips keys with no event report and picks from the rest.
    MetaSearcher::KeyVector keys = {80004, 80000, 80001};
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 3);
    EXPECT_TRUE(out[0].empty()); // 80004 has no event report
    EXPECT_EQ(out[1].size(), 1); // 80000
    EXPECT_EQ(out[2].size(), 1); // 80001
}

TEST_F(BatchGetBestLocationByBackendTest, WeightedRandomTair) {
    MetaSearcher::KeyVector keys = {80000, 80001, 80002, 80003, 80004};
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 5);
    // All 5 keys have Tair locations
    for (size_t i = 0; i < 5; ++i) {
        ASSERT_EQ(out[i].size(), 1) << "key index " << i;
        EXPECT_EQ(out[i][0]->type(), DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
    }
}

TEST_F(BatchGetBestLocationByBackendTest, MixedEventReportAndTair) {
    MetaSearcher::KeyVector keys = {80000, 80001, 80002, 80003, 80004};
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 5);

    // Keys 80000-80003: 1 event report (peer_b) + 1 Tair = 2 locations
    for (size_t i = 0; i < 4; ++i) {
        ASSERT_EQ(out[i].size(), 2) << "key index " << i;
        int er_count = 0, tair_count = 0;
        for (const auto &loc : out[i]) {
            if (loc->type() == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2)
                er_count++;
            if (loc->type() == DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL)
                tair_count++;
        }
        EXPECT_EQ(er_count, 1);
        EXPECT_EQ(tair_count, 1);
    }
    // Key 80004: only Tair (no event report)
    ASSERT_EQ(out[4].size(), 1);
    EXPECT_EQ(out[4][0]->type(), DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL);
}

TEST_F(BatchGetBestLocationByBackendTest, EmptySelectorsBackwardCompat) {
    MetaSearcher::KeyVector keys = {80000};
    std::vector<BackendSelector> selectors = {};

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 1);
    // No selectors → no backend processing → empty result per key
    EXPECT_TRUE(out[0].empty());
}

TEST_F(BatchGetBestLocationByBackendTest, NoLocationsAtAll) {
    MetaSearcher::KeyVector keys = {99999}; // nonexistent key
    std::vector<BackendSelector> selectors = {
        {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX},
        {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
    };

    LocationsPerKey out;
    ErrorCode ec =
        meta_searcher_->BatchGetBestLocationByBackend(request_context_.get(), keys, out, &policy_, selectors);
    ASSERT_EQ(ec, ErrorCode::EC_OK);
    ASSERT_EQ(out.size(), 1);
    EXPECT_TRUE(out[0].empty());
}

class HostCacheRemoteTest : public MetaSearcherTest {
protected:
    const MetaSearcher::KeyVector keys_ = {91000, 91001, 91002, 91003, 91004, 91005};
    CacheLocationMapVector locations_{keys_.size()};

    void Add(size_t index,
             DataStorageType type,
             const std::string &host,
             const std::vector<std::string> &names = {"tp0"},
             CacheLocationStatus status = CLS_SERVING) {
        const bool event = type == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5 ||
                           type == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
        const std::string id =
            event ? "kvs#" +
                        std::string(type == DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2 ? "event_report_l2"
                                                                                               : "event_report_l1p5") +
                        "#mem#" + host
                  : host;
        std::vector<LocationSpec> specs;
        for (const auto &name : names) {
            specs.emplace_back(name, (event ? "event_report://" : "tair://") + host + "/objects");
        }
        locations_[index][id] = std::make_shared<CacheLocation>(id, status, type, specs.size(), specs);
    }

    void Store() {
        auto copy = locations_;
        PropertyMapVector properties;
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), keys_, copy, properties).ec);
    }

    ErrorCode QueryCrossNodeMamba(const std::vector<LocationSpecGroup> &groups,
                                  size_t top_k,
                                  bool eagle,
                                  std::vector<MetaSearcher::HostCacheMatch> &matches) {
        return meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                          keys_,
                                                          eagle,
                                                          {"mem"},
                                                          groups,
                                                          matches,
                                                          nullptr,
                                                          top_k,
                                                          {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL},
                                                          &policy_,
                                                          /*cross_node_tp=*/true);
    }

    std::map<std::string, std::pair<int64_t, int64_t>>
    Query(size_t count, bool p2p, const std::vector<LocationSpecGroup> &groups = {}, bool eagle = false) {
        std::vector<DataStorageType> backend_types = {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL};
        if (p2p) {
            backend_types.push_back(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2);
        }
        return Query(count, backend_types, groups, eagle);
    }

    std::map<std::string, std::pair<int64_t, int64_t>> Query(size_t count,
                                                             const std::vector<DataStorageType> &backend_types,
                                                             const std::vector<LocationSpecGroup> &groups = {},
                                                             bool eagle = false,
                                                             size_t window_blocks = 0) {
        std::vector<MetaSearcher::HostCacheMatch> matches;
        auto ec =
            window_blocks > 0 ? meta_searcher_->PrefixMatchWithSwaByHost(request_context_.get(),
                                                                         keys_,
                                                                         window_blocks,
                                                                         eagle,
                                                                         {"mem"},
                                                                         groups,
                                                                         matches,
                                                                         nullptr,
                                                                         count,
                                                                         backend_types,
                                                                         &policy_)
            : groups.empty()
                ? meta_searcher_->PrefixMatchByHost(
                      request_context_.get(), keys_, eagle, {"mem"}, matches, nullptr, count, backend_types, &policy_)
                : meta_searcher_->PrefixMatchWithMambaByHost(request_context_.get(),
                                                             keys_,
                                                             eagle,
                                                             {"mem"},
                                                             groups,
                                                             matches,
                                                             nullptr,
                                                             count,
                                                             backend_types,
                                                             &policy_);
        EXPECT_EQ(EC_OK, ec);
        std::map<std::string, std::pair<int64_t, int64_t>> result;
        for (const auto &match : matches) {
            EXPECT_GE(match.global, match.local);
            EXPECT_LE(match.global, keys_.size());
            result.emplace(match.host_ip_port, std::make_pair(match.local, match.global));
        }
        return result;
    }
};

TEST_F(HostCacheRemoteTest, BaseBackendsBridgeLocalHolesAndBudgetCountsLogicalHosts) {
    for (const auto &host : {"worker:80@0", "worker:80@1"}) {
        Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, host);
        Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, host);
    }
    Add(0, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Add(3, DataStorageType::DATA_STORAGE_TYPE_NFS, "nfs:90");
    Add(4, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD, "ssd:90");
    Add(5, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Store();
    const auto local = Query(0, false);
    ASSERT_EQ(2u, local.size()); // Cold storage addresses never become workers.
    EXPECT_EQ(std::make_pair(1L, 1L), local.at("worker:80@0"));
    const auto top_one = Query(1, false);
    EXPECT_EQ(std::make_pair(1L, 3L), top_one.at("worker:80@0"));
    EXPECT_EQ(std::make_pair(1L, 1L), top_one.at("worker:80@1"));
    const auto all = Query(20, false);
    EXPECT_EQ(std::make_pair(1L, 3L), all.at("worker:80@0"));
    EXPECT_EQ(std::make_pair(1L, 3L), all.at("worker:80@1"));
    EXPECT_EQ(all, Query(20, true));
}

TEST_F(HostCacheRemoteTest, ZeroLocalPrefixUsesRequestedRemoteBackends) {
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80");
    Add(4, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Add(2, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer:80");
    Add(3, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer:80");
    Store();

    const auto tair = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    const auto p2p = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    const std::vector<std::pair<std::vector<DataStorageType>, int64_t>> cases = {
        {{tair}, 2}, {{p2p}, 1}, {{tair, p2p}, 4}};
    // Eagle removes the single local prefix block. Remote sources can still extend it.
    for (const auto &[backends, expected_global] : cases) {
        const auto matches = Query(1, backends, {}, true);
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(std::make_pair(0L, expected_global), matches.at("worker:80"));
        EXPECT_TRUE(Query(0, backends, {}, true).empty());
    }
    EXPECT_TRUE(Query(1, std::vector<DataStorageType>{}, {}, true).empty());
}

TEST_F(HostCacheRemoteTest, PositiveLocalHostsHavePriorityOverZeroLocalHosts) {
    for (const auto &host : {"a_zero:80", "b_zero:80", "z_positive:80"}) {
        Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, host);
    }
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "z_positive:80");
    Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "z_positive:80");
    for (size_t i = 1; i < 4; ++i) {
        Add(i, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    }
    Store();

    const auto top_one = Query(1, false, {}, true);
    ASSERT_EQ(1u, top_one.size());
    EXPECT_EQ(std::make_pair(2L, 3L), top_one.at("z_positive:80"));
    const auto top_two = Query(2, false, {}, true);
    ASSERT_EQ(2u, top_two.size());
    EXPECT_EQ(std::make_pair(2L, 3L), top_two.at("z_positive:80"));
    EXPECT_EQ(std::make_pair(0L, 3L), top_two.at("a_zero:80"));
    const auto all = Query(3, false, {}, true);
    ASSERT_EQ(3u, all.size());
    EXPECT_EQ(std::make_pair(0L, 3L), all.at("b_zero:80"));

    const auto local = Query(0, false, {}, true);
    ASSERT_EQ(1u, local.size());
    EXPECT_EQ(std::make_pair(2L, 2L), local.at("z_positive:80"));
    EXPECT_EQ(local, Query(3, std::vector<DataStorageType>{}, {}, true));
}

TEST_F(HostCacheRemoteTest, ZeroGlobalHostsAreOmittedWithoutRefillingTopK) {
    const std::vector<LocationSpecGroup> groups = {LocationSpecGroup("F0", {"full"}),
                                                   LocationSpecGroup("L0", {"linear"})};
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "a_incomplete:80", {"full"});
    for (size_t i = 0; i < 4; ++i) {
        Add(i, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "b_recoverable:80", {"full"});
    }
    Add(3, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90", {"linear"});
    Store();

    // Both hosts have local=0. The shared state only helps the host with a complete Full prefix.
    EXPECT_TRUE(Query(1, false, groups).empty());
    const auto top_two = Query(2, false, groups);
    ASSERT_EQ(1u, top_two.size());
    EXPECT_EQ(std::make_pair(0L, 4L), top_two.at("b_recoverable:80"));
}

TEST_F(HostCacheRemoteTest, CombinedPrefixUsesOnePeerAndMatchesBackendSelection) {
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80");
    Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer_a:80");
    Add(3, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer_b:80");
    Add(4, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer_b:80");
    Add(5, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer_c:80");
    Store();
    EXPECT_EQ(std::make_pair(1L, 3L), Query(1, false).at("worker:80"));
    EXPECT_EQ(std::make_pair(1L, 5L), Query(1, true).at("worker:80"));
    LocationsPerKey selected;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(),
                  {keys_[1], keys_[3], keys_[4], keys_[5]},
                  selected,
                  &policy_,
                  {{DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
                   {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX}}));
    ASSERT_EQ(4u, selected.size());
    EXPECT_FALSE(selected[0].empty());
    ASSERT_EQ(1u, selected[1].size());
    EXPECT_NE(std::string::npos, selected[1][0]->id().find("peer_b"));
    EXPECT_FALSE(selected[2].empty());
    EXPECT_TRUE(selected[3].empty()); // No second peer to append the last block.
}

TEST_F(HostCacheRemoteTest, MambaFullAndLinearSpecsCombineWithoutInventingCompleteStates) {
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full_a", "full_b"}),
        LocationSpecGroup("L0", {"linear_a"}),
        LocationSpecGroup("L1", {"linear_b"}),
    };
    Add(0,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
        "worker:80",
        {"full_a", "full_b", "linear_a", "linear_b"});
    for (size_t i = 1; i < keys_.size(); ++i) {
        Add(i, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90", {"full_a"});
        Add(i, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full_b"});
    }
    Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full_b", "linear_a", "linear_b"});
    Add(4, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full_b", "linear_a"});
    Add(4, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer:80", {"linear_b"});
    Add(5, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "z_other_peer:80", {"linear_a"});
    Store();
    EXPECT_EQ(std::make_pair(1L, 1L), Query(0, false, groups).at("worker:80"));
    EXPECT_EQ(std::make_pair(1L, 3L), Query(1, false, groups).at("worker:80"));
    EXPECT_EQ(std::make_pair(1L, 5L), Query(1, true, groups).at("worker:80"));
    // Eagle removes one Full block before selecting the recoverable Linear endpoint.
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full_a", "full_b"});
    Store();
    EXPECT_EQ(std::make_pair(1L, 5L), Query(1, true, groups, true).at("worker:80"));
}

TEST_F(HostCacheRemoteTest, CrossNodeMambaAliasesAreIsolatedFromPhysicalSpecMatching) {
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"F0", "F0_N0", "F0_N1"}),
        LocationSpecGroup("F1", {"F1", "F1_N0"}),
        LocationSpecGroup("L2", {"L2", "L2_N0", "L2_N12"}),
        LocationSpecGroup("L3", {"L3", "L3_N0"}),
    };
    const auto local = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    Add(0, local, "worker:80", {"F0", "F0_N0", "F0_N1", "F1", "F1_N0", "L2", "L2_N0", "L2_N12", "L3", "L3_N0"});
    Add(1, local, "worker:80", {"F0_N0", "F1_N0", "L2_N0", "L3_N0"});
    Add(2, local, "worker:80", {"F0", "F1_N0", "L2", "L2_N0"});
    Add(3, local, "worker:80", {"F0_N0", "F1", "L2_N0", "L3"});
    Add(4, local, "worker:80", {"F0", "F0_N0", "L2", "L3"});
    Add(5, local, "worker:80", {"F0", "F1", "L2", "L3"});
    Add(0, local, "secondary:80", {"F0_N1", "L2_N12"});
    Store();

    for (size_t top_k : {0, 1}) {
        for (bool eagle : {false, true}) {
            std::vector<MetaSearcher::HostCacheMatch> matches;
            ASSERT_EQ(EC_OK, QueryCrossNodeMamba(groups, top_k, eagle, matches));
            ASSERT_EQ(1u, matches.size());
            EXPECT_EQ("worker:80", matches.front().host_ip_port);
            EXPECT_EQ(eagle ? 2 : 4, matches.front().local);
            EXPECT_EQ(matches.front().local, matches.front().global);
        }
        // The same registered names still require every physical shard in the original mode.
        EXPECT_EQ(std::make_pair(1L, 1L), Query(top_k, false, groups).at("worker:80"));
    }
}

TEST_F(HostCacheRemoteTest, SingleNodeMambaStillRequiresAllPhysicalShards) {
    std::vector<LocationSpecGroup> groups;
    std::vector<std::string> all_shards;
    std::vector<std::string> primary;
    for (size_t i = 0; i < 66; ++i) {
        const std::string name = (i < 65 ? "F" : "L") + std::to_string(i);
        const std::vector<std::string> shards = {name + "_N0", name + "_N1"};
        groups.emplace_back(name, shards);
        all_shards.insert(all_shards.end(), shards.begin(), shards.end());
        primary.push_back(shards.front());
    }
    const auto local = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    Add(0, local, "worker:80", all_shards);
    Add(1, local, "worker:80", primary);
    primary.pop_back(); // Missing the Linear state beyond the first 64 logical bits.
    Add(2, local, "worker:80", primary);
    Store();
    for (size_t top_k : {0, 1}) {
        EXPECT_EQ(std::make_pair(1L, 1L), Query(top_k, false, groups).at("worker:80"));
        std::vector<MetaSearcher::HostCacheMatch> matches;
        ASSERT_EQ(EC_OK, QueryCrossNodeMamba(groups, top_k, false, matches));
        ASSERT_EQ(1u, matches.size());
        EXPECT_EQ(2, matches[0].local);
        EXPECT_EQ(2, matches[0].global);
    }
}

TEST_F(HostCacheRemoteTest, CrossNodeMambaRequiresUsableFullAndLinearSpecs) {
    for (bool missing_full : {false, true}) {
        const std::vector<LocationSpecGroup> groups = {
            LocationSpecGroup("F0", {missing_full ? "F0_N1" : "F0"}),
            LocationSpecGroup("L1", {missing_full ? "L1" : "L1_N12"}),
        };
        for (size_t top_k : {0, 1}) {
            std::vector<MetaSearcher::HostCacheMatch> matches;
            EXPECT_EQ(EC_BADARGS, QueryCrossNodeMamba(groups, top_k, false, matches));
            EXPECT_TRUE(matches.empty());
        }
    }
}

TEST_F(HostCacheRemoteTest, NonServingBaseLocationsCannotExtendPrefix) {
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "writing:90", {"tp0"}, CLS_WRITING);
    Store();
    EXPECT_EQ(std::make_pair(1L, 1L), Query(1, false).at("worker:80"));
}

TEST_F(HostCacheRemoteTest, LinearCoverageCountsSpecPositionsLikeBackendQuery) {
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full"}),
        LocationSpecGroup("L0", {"a", "b", "c"}),
        LocationSpecGroup("L1", {"d"}),
    };
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full", "a", "b", "c", "d"});
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full", "d"});
    Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full", "a", "b", "c"});
    Add(3, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {"full", "a", "b", "c"});
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer_a:80", {"a", "b", "c"});
    Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer_b:80", {"d"});
    Add(3, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer_b:80", {"d"});
    Store();
    // Three missing specs on A beat two on B, even though B would restore a later endpoint.
    EXPECT_EQ(std::make_pair(1L, 2L), Query(1, true, groups).at("worker:80"));
    LocationsPerKey selected;
    ASSERT_EQ(EC_OK,
              meta_searcher_->BatchGetBestLocationByBackend(
                  request_context_.get(),
                  {keys_[1], keys_[1], keys_[1], keys_[2], keys_[3]},
                  selected,
                  &policy_,
                  {{DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_COVERAGE}},
                  {"a", "b", "c", "d", "d"}));
    ASSERT_EQ(5u, selected.size());
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_EQ(1u, selected[i].size());
        EXPECT_NE(std::string::npos, selected[i][0]->id().find("peer_a"));
    }
    EXPECT_TRUE(selected[3].empty());
    EXPECT_TRUE(selected[4].empty());
}

TEST_F(HostCacheRemoteTest, SwaCoverageSelectsOnePeerBySpecCountRatherThanFarthestWindow) {
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full"}),
        LocationSpecGroup("W0", {"a", "b", "c"}),
        LocationSpecGroup("W1", {"d"}),
    };
    const auto local = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5;
    const auto p2p = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    Add(0, local, "worker:80", {"full", "a", "b", "c", "d"});
    Add(1, local, "worker:80", {"full", "d"});
    Add(1, p2p, "peer_a:80", {"a", "b", "c"});
    for (size_t i : {2u, 3u}) {
        Add(i, local, "worker:80", {"full", "a", "b", "c"});
        Add(i, p2p, "peer_b:80", {"d"});
    }
    Store();
    // A adds three spec positions, B adds two. B could complete the later
    // B3/B4 window, but the actual COVERAGE strategy picks A, yielding B1/B2.
    EXPECT_EQ(std::make_pair(1L, 2L), Query(1, std::vector<DataStorageType>{p2p}, groups, false, 2).at("worker:80"));
    EXPECT_EQ(std::make_pair(1L, 1L), Query(0, std::vector<DataStorageType>{p2p}, groups, false, 2).at("worker:80"));
}

TEST_F(HostCacheRemoteTest, SwaZeroLocalHostsRespectTopKAndDoNotStitchPeers) {
    const std::vector<LocationSpecGroup> groups = {
        LocationSpecGroup("F0", {"full"}),
        LocationSpecGroup("W0", {"window"}),
    };
    const auto local = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5;
    const auto p2p = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    for (size_t i = 0; i < keys_.size(); ++i) {
        Add(i, local, "worker_a:80", {"full"});
        Add(i, local, "worker_b:80", {"full"});
    }
    Add(3, p2p, "peer_a:80", {"window"});
    Add(4, p2p, "peer_b:80", {"window"});
    Add(5, p2p, "peer_b:80", {"window"});
    Store();
    EXPECT_TRUE(Query(2, std::vector<DataStorageType>{p2p}, groups, false, 3).empty());
    // One peer can now complete a window. Both workers still have local=0;
    // K=1 chooses worker_a by host order and omits unselected zero hosts.
    Add(3, p2p, "peer_b:80", {"window"});
    Store();
    auto matches = Query(1, std::vector<DataStorageType>{p2p}, groups, false, 3);
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ(std::make_pair(0L, 6L), matches.at("worker_a:80"));
    matches = Query(2, std::vector<DataStorageType>{p2p}, groups, false, 3);
    ASSERT_EQ(2u, matches.size());
    EXPECT_EQ(std::make_pair(0L, 6L), matches.at("worker_b:80"));
    // A positive local hit outranks worker_a. Top K limits remote evaluation,
    // while worker_a remains in the response with global=local.
    Add(0, local, "worker_a:80", {"full", "window"});
    Add(0, local, "worker_b:80", {"full", "window"});
    Add(1, local, "worker_b:80", {"full", "window"});
    Store();
    matches = Query(1, std::vector<DataStorageType>{p2p}, groups, false, 3);
    EXPECT_EQ(std::make_pair(1L, 1L), matches.at("worker_a:80"));
    EXPECT_EQ(std::make_pair(2L, 6L), matches.at("worker_b:80"));
}

TEST_F(HostCacheRemoteTest, BaseSelectionIsSharedAcrossHostsAndHonorsPolicy) {
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker_a:80");
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker_b:80");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Store();
    class CountingPolicy : public WeightSLPolicy {
    public:
        mutable size_t calls = 0;
        uint32_t weight = 1;
        uint32_t GetWeight(const CacheLocation &) const override {
            ++calls;
            return weight;
        }
    } policy;
    std::vector<MetaSearcher::HostCacheMatch> matches;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                keys_,
                                                false,
                                                {"mem"},
                                                matches,
                                                nullptr,
                                                1,
                                                {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL},
                                                &policy));
    const size_t one_host_calls = policy.calls;
    EXPECT_GT(one_host_calls, 0u);
    policy.calls = 0;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                keys_,
                                                false,
                                                {"mem"},
                                                matches,
                                                nullptr,
                                                2,
                                                {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL},
                                                &policy));
    ASSERT_EQ(2u, matches.size());
    EXPECT_EQ(one_host_calls, policy.calls);
    EXPECT_EQ(2, matches[0].global);
    EXPECT_EQ(2, matches[1].global);
    policy.weight = 0;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                keys_,
                                                false,
                                                {"mem"},
                                                matches,
                                                nullptr,
                                                2,
                                                {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL},
                                                &policy));
    ASSERT_EQ(2u, matches.size());
    EXPECT_EQ(1, matches[0].global);
    EXPECT_EQ(1, matches[1].global);
}

TEST_F(HostCacheRemoteTest, BaseSelectionCachesEligibilityByTairAuthority) {
    const DataStorageType tair = DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL;
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80");
    for (size_t i = 1; i <= 4; ++i) {
        Add(i, tair, i <= 2 ? "storage:90" : "storage:901");
    }
    Store();
    class CountingPolicy : public NamedStorageWeightedSLPolicy {
    public:
        using NamedStorageWeightedSLPolicy::NamedStorageWeightedSLPolicy;
        mutable std::vector<std::string> calls;
        CacheLocationConstPtr SelectForMatch(CacheLocationValueView locs,
                                             CheckLocDataExistFunc check,
                                             std::vector<std::string> &prune_ids) const override {
            calls.push_back((*locs.begin())->id());
            return NamedStorageWeightedSLPolicy::SelectForMatch(locs, std::move(check), prune_ids);
        }
    } policy({{"storage:90", 1}, {"storage:901", 0}});
    std::vector<MetaSearcher::HostCacheMatch> matches;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchByHost(
                  request_context_.get(), keys_, false, {"mem"}, matches, nullptr, 1, {tair}, &policy));
    EXPECT_EQ((std::vector<std::string>{"storage:90", "storage:901"}), policy.calls);
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ(std::make_pair(1L, 3L), std::make_pair(matches[0].local, matches[0].global));
}

TEST_F(HostCacheRemoteTest, FallbackHostViewAndCandidateWithoutKey0PreserveSpecs) {
    locations_[0]["fallback-loc-0"] =
        std::make_shared<CacheLocation>("fallback-loc-0",
                                        CLS_SERVING,
                                        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                        1,
                                        std::vector<LocationSpec>{{"tp0", "event_report://fallback-worker:8080/mem"}});
    Add(0, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker_b:80");
    Add(1, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90");
    Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker_b:80");
    Store();
    MetaSearcher::HostCacheQueryCallbacks callbacks;
    callbacks.list_candidate_hosts = [](const std::vector<std::string> &) {
        return std::vector<std::string>{"worker_b:80"};
    };
    std::vector<MetaSearcher::HostCacheMatch> matches;
    ASSERT_EQ(EC_OK,
              meta_searcher_->PrefixMatchByHost(request_context_.get(),
                                                keys_,
                                                false,
                                                {"mem"},
                                                matches,
                                                &callbacks,
                                                2,
                                                {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL},
                                                &policy_));
    ASSERT_EQ(2u, matches.size());
    EXPECT_EQ("fallback-worker:8080", matches[0].host_ip_port);
    EXPECT_EQ(std::make_pair(1L, 2L), std::make_pair(matches[0].local, matches[0].global));
    EXPECT_EQ("worker_b:80", matches[1].host_ip_port);
    EXPECT_EQ(std::make_pair(0L, 3L), std::make_pair(matches[1].local, matches[1].global));
}

TEST_F(HostCacheRemoteTest, GroupedPrefixSupportsMoreThan64Specs) {
    std::vector<std::string> full_specs, state_specs, all_specs;
    for (int i = 0; i < 33; ++i) {
        full_specs.push_back("f" + std::to_string(i));
        state_specs.push_back("l" + std::to_string(i));
    }
    all_specs = full_specs;
    all_specs.insert(all_specs.end(), state_specs.begin(), state_specs.end());
    Add(0, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", all_specs);
    Add(1,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
        "worker:80",
        {full_specs.begin(), full_specs.end() - 1});
    Add(1, DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "storage:90", {full_specs.back()});
    Add(1, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, "peer:80", state_specs);
    Add(2, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, "worker:80", {all_specs.begin(), all_specs.end() - 1});
    Store();
    const std::map<std::string, std::pair<int64_t, int64_t>> matches =
        Query(1, true, {LocationSpecGroup("F0", full_specs), LocationSpecGroup("L0", state_specs)});
    ASSERT_EQ(1u, matches.size());
    EXPECT_EQ(std::make_pair(1L, 2L), matches.at("worker:80"));
}

class LocationLifetimeTest : public MetaSearcherTest {
public:
    void SetUp() override {
        MetaSearcherTest::SetUp();
        auto backend = std::make_unique<LifetimeDeleteBackend>();
        ASSERT_EQ(EC_OK, backend->Init("test", ConstructMetaStorageBackendConfig()));
        ASSERT_EQ(EC_OK, backend->Open());
        backend_ = backend.get();
        meta_indexer_->backend_manager_->persistent_backend_->Close();
        meta_indexer_->backend_manager_->persistent_backend_ = std::move(backend);
        meta_indexer_->backend_manager_->cache_backend_.reset();
    }

    void Seed(const KeyVector &keys,
              const std::vector<int64_t> &times,
              DataStorageType type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2) {
        std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> tasks;
        for (size_t i = 0; i < keys.size(); ++i) {
            tasks.push_back({{id_, type, CLS_SERVING, {LocationSpec("tp0", uri_), LocationSpec("tp1", uri_)}}});
        }
        std::vector<ErrorCode> results;
        ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), keys, tasks, results));
        auto result = meta_indexer_->ReadModifyWriteLocation(
            request_context_.get(),
            keys,
            LocationIdsPerKey(keys.size(), {id_}),
            [&times](const auto &ecs, const auto &, size_t index, CacheLocationVector &locations, auto &) {
                auto location = std::make_shared<CacheLocation>(*locations.front());
                location->set_create_time(times[index]);
                locations.front() = std::move(location);
                return LocationModifierResult{MA_OK, ecs};
            },
            true,
            false);
        ASSERT_EQ(EC_OK, result.ec);
    }

    CacheLocationConstPtr Read(int64_t key) {
        std::vector<CacheLocationMap> maps;
        EXPECT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {key}, BlockMask{}, maps));
        return maps.at(0).at(id_);
    }

    ErrorCode Delete(const KeyVector &keys,
                     const std::vector<std::string> &specs,
                     MetaSearcher::DeletedLocationAgeStats &stats,
                     MetaSearcher::AcquireMetadataWriteLeaseFunc lease = nullptr) {
        std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> tasks(keys.size(), {{id_, specs}});
        std::vector<std::vector<ErrorCode>> results;
        return meta_searcher_->BatchDeleteLocationSpecs(
            request_context_.get(), keys, tasks, results, nullptr, lease, &stats);
    }

    const std::string id_ = "kvs#event_report_l2#mem#lifetime-host:8080";
    const std::string uri_ = "event_report://lifetime-host:8080/mem?size=1";
    LifetimeDeleteBackend *backend_ = nullptr;
};

TEST_F(LocationLifetimeTest, PreservesEventReportCreationOnMergeAndSnapshot) {
    for (const auto type : {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
                            DataStorageType::DATA_STORAGE_TYPE_NFS}) {
        const int64_t key = static_cast<int64_t>(type);
        Seed({key}, {123}, type);
        std::vector<ErrorCode> results;
        std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge = {
            {{id_, type, CLS_SERVING, {LocationSpec("tp0", uri_)}}}};
        ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {key}, merge, results));
        EXPECT_EQ(IsEventReportStorageType(type), Read(key)->create_time() == 123);

        std::vector<std::vector<MetaSearcher::ReplaceLocationSpecsTask>> snapshot = {
            {{id_, type, CLS_SERVING, {LocationSpec("tp0", uri_)}}}};
        ASSERT_EQ(EC_OK, meta_searcher_->BatchReplaceLocationSpecs(request_context_.get(), {key}, snapshot, results));
        EXPECT_EQ(IsEventReportStorageType(type), Read(key)->create_time() == 123);

        // The single-spec replacement constructs a fresh CacheLocation rather than copying it.
        std::vector<MetaSearcher::MergeLocationSpecsTask> flat = merge.front();
        ASSERT_EQ(EC_OK,
                  meta_searcher_->BatchMergeLocationSpecsFlat(request_context_.get(), {key}, {0, 1}, flat, results));
        EXPECT_EQ(IsEventReportStorageType(type), Read(key)->create_time() == 123);
    }
}

TEST_F(LocationLifetimeTest, CountsOnlyWholeSuccessfulDeletesAndUsesOneRead) {
    const int64_t now = TimestampUtil::GetCurrentTimeUs();
    Seed({101, 102}, {now - 1000000, now - 3000000});
    MetaSearcher::DeletedLocationAgeStats stats;
    ASSERT_EQ(EC_OK, Delete({101, 102}, {"tp0"}, stats));
    EXPECT_EQ(0u, stats.count);
    EXPECT_EQ(now - 1000000, Read(101)->create_time());
    ASSERT_EQ(EC_OK, Delete({101, 102}, {"missing"}, stats));
    EXPECT_EQ(0u, stats.count);

    backend_->target_reads = 0;
    ASSERT_EQ(EC_OK, Delete({101, 102}, {"tp1"}, stats));
    const int64_t elapsed = TimestampUtil::GetCurrentTimeUs() - now;
    EXPECT_EQ(2u, backend_->target_reads);
    ASSERT_EQ(2u, stats.count);
    EXPECT_GE(stats.min_us, 1000000);
    EXPECT_LE(stats.min_us, 1000000 + elapsed);
    EXPECT_GE(stats.max_us, 3000000);
    EXPECT_LE(stats.max_us, 3000000 + elapsed);
    EXPECT_GE(stats.avg_us, 2000000);
    EXPECT_LE(stats.avg_us, 2000000 + elapsed);

    ASSERT_EQ(EC_OK, Delete({101, 102, 999}, {"tp0", "tp1"}, stats));
    EXPECT_EQ(0u, stats.count);
    std::vector<CacheLocationMap> maps;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchGetLocation(request_context_.get(), {101, 102}, BlockMask{}, maps));
    EXPECT_TRUE(maps[0].empty());
    EXPECT_TRUE(maps[1].empty());

    const int64_t before_recreate = TimestampUtil::GetCurrentTimeUs();
    std::vector<std::vector<MetaSearcher::MergeLocationSpecsTask>> merge = {
        {{id_, DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, CLS_SERVING, {LocationSpec("tp0", uri_)}}}};
    std::vector<ErrorCode> results;
    ASSERT_EQ(EC_OK, meta_searcher_->BatchMergeLocationSpecs(request_context_.get(), {101}, merge, results));
    EXPECT_GE(Read(101)->create_time(), before_recreate);
}

TEST_F(LocationLifetimeTest, ExcludesFailedDeletesAndCountsRetryOnce) {
    Seed({201, 202}, {123, 456});
    backend_->failed_key = 202;
    MetaSearcher::DeletedLocationAgeStats stats;
    EXPECT_NE(EC_OK, Delete({201, 202}, {"tp0", "tp1"}, stats));
    EXPECT_EQ(1u, stats.count);
    EXPECT_EQ(stats.min_us, stats.max_us);
    EXPECT_EQ(stats.min_us, stats.avg_us);
    EXPECT_EQ(456, Read(202)->create_time());

    backend_->failed_key.reset();
    ASSERT_EQ(EC_OK, Delete({201, 202}, {"tp0", "tp1"}, stats));
    EXPECT_EQ(1u, stats.count);
    ASSERT_EQ(EC_OK, Delete({201, 202}, {"tp0", "tp1"}, stats));
    EXPECT_EQ(0u, stats.count);
}

TEST_F(LocationLifetimeTest, IgnoresInvalidTimestampsAndFencedDeletes) {
    Seed({301, 302, 303}, {0, std::numeric_limits<int64_t>::max(), 123});
    MetaSearcher::DeletedLocationAgeStats stats;
    auto reject = [] { return std::make_pair(EC_NODE_NOT_REGISTERED, MetaSearcher::MetadataWriteLease{}); };
    EXPECT_NE(EC_OK, Delete({301, 302, 303}, {"tp0", "tp1"}, stats, reject));
    EXPECT_EQ(0u, stats.count);
    ASSERT_EQ(EC_OK, Delete({301, 302, 303}, {"tp0", "tp1"}, stats));
    EXPECT_EQ(1u, stats.count);
}

TEST_F(LocationLifetimeTest, ConcurrentDeletesObserveOneLifetime) {
    Seed({401}, {123});
    auto remove = [this] {
        RequestContext context("concurrent_lifetime_delete");
        std::vector<std::vector<MetaSearcher::DeleteLocationSpecsTask>> tasks = {{{id_, {"tp0", "tp1"}}}};
        std::vector<std::vector<ErrorCode>> results;
        MetaSearcher::DeletedLocationAgeStats stats;
        EXPECT_EQ(EC_OK,
                  meta_searcher_->BatchDeleteLocationSpecs(&context, {401}, tasks, results, nullptr, nullptr, &stats));
        return stats.count;
    };
    auto first = std::async(std::launch::async, remove);
    auto second = std::async(std::launch::async, remove);
    EXPECT_EQ(1u, first.get() + second.get());
}

TEST_F(MetaSearcherTest, RequestScopedCheckLocDataExistOverridesSearcherDefault) {
    auto *backend = ReplaceWithPrefixReadBackend();
    int default_calls = 0;
    auto searcher = std::make_shared<MetaSearcher>(
        meta_indexer_,
        [&default_calls](const CacheLocation &) {
            ++default_calls;
            return false;
        },
        nullptr);

    const std::string loc_id = "kvs#event_report_l2#mem#10.0.0.1:8001";
    auto loc = std::make_shared<CacheLocation>(
        loc_id,
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "event_report://10.0.0.1:8001/mem")});
    const std::string l1p5_loc_id = "kvs#event_report_l1p5#mem#10.0.0.2:8001";
    auto l1p5_loc = std::make_shared<CacheLocation>(
        l1p5_loc_id,
        CacheLocationStatus::CLS_SERVING,
        DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
        1,
        std::vector<LocationSpec>{LocationSpec("tp0", "event_report://10.0.0.2:8001/mem")});
    auto tair = std::make_shared<CacheLocation>("tair",
                                                CacheLocationStatus::CLS_SERVING,
                                                DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                                1,
                                                std::vector<LocationSpec>{LocationSpec("tp0", "tair://storage/tp0")});
    CacheLocationMapVector maps(2);
    ASSERT_TRUE(maps[0].emplace(loc_id, loc).second);
    ASSERT_TRUE(maps[0].emplace(l1p5_loc_id, l1p5_loc).second);
    ASSERT_TRUE(maps[1].emplace(loc_id, loc).second);
    ASSERT_TRUE(maps[0].emplace("tair", tair).second);
    ASSERT_TRUE(maps[1].emplace("tair", tair).second);
    PropertyMapVector props;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {501, 502}, maps, props).ec);
    backend->ResetReadCounts();

    int override_calls = 0;
    CheckLocDataExistFunc override_check = [&override_calls](const CacheLocation &) {
        ++override_calls;
        return true;
    };

    // 1. BatchGetBestLocationByBackend (also skips unselected EventReport tier L1P5 on key 501)
    {
        LocationsPerKey out;
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX}};
        ASSERT_EQ(EC_OK,
                  searcher->BatchGetBestLocationByBackend(
                      request_context_.get(), {501, 502}, out, &policy_, selectors, {}, BlockMask{}, override_check));
        EXPECT_EQ(0, default_calls);
        EXPECT_EQ(4, override_calls); // Two Tair and two selected L2 replicas.
        ASSERT_EQ(2u, out.size());
        EXPECT_EQ(1u, out[0].size());
        EXPECT_EQ(1u, out[1].size());
    }

    // 2. Ordinary reads only check the two Tair replicas.
    {
        override_calls = 0;
        CacheLocationVector out;
        ASSERT_EQ(
            EC_OK,
            searcher->BatchGetBestLocation(request_context_.get(), {501, 502}, out, &policy_, {}, override_check));
        EXPECT_EQ(0, default_calls);
        EXPECT_EQ(2, override_calls);
        ASSERT_EQ(2u, out.size());
        EXPECT_TRUE(out[0]->HasSpecs());
        EXPECT_TRUE(out[1]->HasSpecs());
    }

    // 3. PrefixMatch
    {
        override_calls = 0;
        CacheLocationVector out;
        ASSERT_EQ(
            EC_OK,
            searcher->PrefixMatch(request_context_.get(), {501, 502}, BlockMask{}, out, &policy_, {}, override_check));
        EXPECT_EQ(0, default_calls);
        EXPECT_EQ(2, override_calls);
        ASSERT_EQ(2u, out.size());
    }

    // 4. ReverseRollSlideWindowMatch
    {
        override_calls = 0;
        CacheLocationVector out;
        ASSERT_EQ(EC_OK,
                  searcher->ReverseRollSlideWindowMatch(
                      request_context_.get(), {501, 502}, 2, out, &policy_, {}, override_check));
        EXPECT_EQ(8u, backend->CompactReadCount());
        EXPECT_EQ(0u, backend->LocationValueReadCount());
        EXPECT_EQ(0, default_calls);
        EXPECT_EQ(2, override_calls);
        ASSERT_EQ(2u, out.size());
        EXPECT_TRUE(out[0]->HasSpecs());
    }

    // 5. Fallback to searcher's default when override is omitted
    {
        LocationsPerKey out;
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2, LocationSelectStrategy::LSS_V6D_PREFIX}};
        ASSERT_EQ(
            EC_OK,
            searcher->BatchGetBestLocationByBackend(request_context_.get(), {501, 502}, out, &policy_, selectors));
        EXPECT_EQ(4, default_calls);
        ASSERT_EQ(2u, out.size());
        EXPECT_TRUE(out[0].empty());
        EXPECT_TRUE(out[1].empty());
    }
}

TEST_F(MetaSearcherTest, BatchStorageExistenceCheckAcrossReadQueries) {
    int per_loc_ordinary_calls = 0;
    int per_loc_event_calls = 0;
    std::vector<int64_t> pruned_keys;
    std::vector<std::vector<std::string>> pruned_loc_ids;
    auto searcher = std::make_shared<MetaSearcher>(
        meta_indexer_,
        [&](const CacheLocation &loc) {
            if (IsEventReportStorageType(loc.type())) {
                ++per_loc_event_calls;
            } else {
                ++per_loc_ordinary_calls;
            }
            return true;
        },
        [&](const std::vector<int64_t> &keys,
            const std::vector<std::vector<std::string>> &loc_ids,
            const std::vector<std::vector<std::string>> &,
            bool) {
            pruned_keys.insert(pruned_keys.end(), keys.begin(), keys.end());
            pruned_loc_ids.insert(pruned_loc_ids.end(), loc_ids.begin(), loc_ids.end());
        });

    auto make_tair = [](const std::string &id) {
        return std::make_shared<CacheLocation>(id,
                                               CacheLocationStatus::CLS_SERVING,
                                               DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
                                               1,
                                               std::vector<LocationSpec>{LocationSpec("tp0", "tair://storage/" + id)});
    };
    auto make_event = [](const std::string &id) {
        return std::make_shared<CacheLocation>(
            id,
            CacheLocationStatus::CLS_SERVING,
            DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2,
            1,
            std::vector<LocationSpec>{LocationSpec("tp0", "event_report://10.0.0.1:8001/mem")});
    };

    // Keys 601, 602, 604 have Tair locations (603 is absent -> prefix gap); 601 also has an EventReport location.
    CacheLocationMapVector maps(4);
    maps[0].emplace("tair_601", make_tair("tair_601"));
    maps[0].emplace("kvs#event_report_l2#mem#10.0.0.1:8001", make_event("kvs#event_report_l2#mem#10.0.0.1:8001"));
    maps[1].emplace("tair_602", make_tair("tair_602"));
    maps[2].emplace("tair_604", make_tair("tair_604"));
    maps[3].emplace("event_607", make_event("event_607"));
    PropertyMapVector props;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {601, 602, 604, 607}, maps, props).ec);

    // 1. BatchGetBestLocation checks the three Tair replicas in one batch and skips EventReport.
    {
        int batch_calls = 0;
        size_t batch_loc_count = 0;
        per_loc_ordinary_calls = 0;
        per_loc_event_calls = 0;
        pruned_keys.clear();
        pruned_loc_ids.clear();
        CacheLocationVector out;
        auto batch_check = [&](const std::vector<const CacheLocation *> &locs) {
            ++batch_calls;
            batch_loc_count += locs.size();
            MetaSearcher::StorageLocationExistResult res;
            for (const auto *loc : locs) {
                if (loc->id() == "tair_602") {
                    res.missing.insert(loc);
                }
            }
            return res;
        };
        ASSERT_EQ(EC_OK,
                  searcher->BatchGetBestLocation(
                      request_context_.get(), {601, 602, 603, 604}, out, &policy_, {}, {}, batch_check));
        EXPECT_EQ(1, batch_calls);
        EXPECT_EQ(3u, batch_loc_count);
        EXPECT_EQ(0, per_loc_ordinary_calls);
        EXPECT_EQ(0, per_loc_event_calls);
        ASSERT_EQ(4u, out.size());
        EXPECT_TRUE(out[0]->HasSpecs());
        EXPECT_FALSE(out[1]->HasSpecs()); // tair_602 marked missing
        EXPECT_FALSE(out[2]->HasSpecs()); // 603 EC_NOENT
        EXPECT_TRUE(out[3]->HasSpecs());
        EXPECT_EQ((std::vector<int64_t>{602}), pruned_keys);
    }

    // 2. PrefixMatch (no prune): only checks prefix [601, 602] before gap 603; does NOT query 604.
    {
        int batch_calls = 0;
        std::set<std::string> checked_ids;
        per_loc_ordinary_calls = 0;
        per_loc_event_calls = 0;
        CacheLocationVector out;
        auto batch_check = [&](const std::vector<const CacheLocation *> &locs) {
            ++batch_calls;
            for (const auto *loc : locs) {
                checked_ids.insert(loc->id());
            }
            return MetaSearcher::StorageLocationExistResult{};
        };
        ASSERT_EQ(EC_OK,
                  searcher->PrefixMatch(
                      request_context_.get(), {601, 602, 603, 604}, BlockMask{}, out, &policy_, {}, {}, batch_check));
        EXPECT_EQ(1, batch_calls);
        EXPECT_EQ((std::set<std::string>{"tair_601", "tair_602"}), checked_ids);
        EXPECT_EQ(0, per_loc_ordinary_calls);
        EXPECT_EQ(0, per_loc_event_calls);
        EXPECT_EQ(2u, out.size());

        // Report-only key 607 rules out both the prefix and the only window before probing Tair.
        const MetaSearcher::KeyVector keys = {607, 601};
        batch_calls = 0;
        ASSERT_EQ(EC_OK,
                  searcher->PrefixMatch(request_context_.get(), keys, BlockMask{}, out, &policy_, {}, {}, batch_check));
        EXPECT_TRUE(out.empty());
        EXPECT_EQ(0, batch_calls);

        batch_calls = 0;
        ASSERT_EQ(
            EC_OK,
            searcher->ReverseRollSlideWindowMatch(request_context_.get(), keys, 2, out, &policy_, {}, {}, batch_check));
        ASSERT_EQ(2u, out.size());
        EXPECT_FALSE(out[0]->HasSpecs());
        EXPECT_FALSE(out[1]->HasSpecs());
        EXPECT_EQ(0, batch_calls);
    }

    // 3. PrefixMatch (with prune): prefix batch detects missing tair_601, tail batch checks 604, 0 per-loc ordinary
    // calls.
    {
        int batch_calls = 0;
        per_loc_ordinary_calls = 0;
        pruned_keys.clear();
        pruned_loc_ids.clear();
        CacheLocationVector out;
        auto batch_check = [&](const std::vector<const CacheLocation *> &locs) {
            ++batch_calls;
            MetaSearcher::StorageLocationExistResult res;
            for (const auto *loc : locs) {
                if (loc->id() == "tair_601" || loc->id() == "tair_604") {
                    res.missing.insert(loc);
                }
            }
            return res;
        };
        ASSERT_EQ(EC_OK,
                  searcher->PrefixMatch(
                      request_context_.get(), {601, 602, 603, 604}, BlockMask{}, out, &policy_, {}, {}, batch_check));
        EXPECT_EQ(2, batch_calls); // 1 for prefix [601, 602] + 1 for tail [604]
        EXPECT_EQ(0, per_loc_ordinary_calls);
        EXPECT_EQ((std::vector<int64_t>{601, 604}), pruned_keys);
    }

    // 4. ReverseRollSlideWindowMatch (sw_size=2): skips isolated 604 and checks only [601, 602] once.
    {
        int batch_calls = 0;
        std::set<std::string> checked_ids;
        per_loc_ordinary_calls = 0;
        CacheLocationVector out;
        auto batch_check = [&](const std::vector<const CacheLocation *> &locs) {
            ++batch_calls;
            for (const auto *loc : locs) {
                checked_ids.insert(loc->id());
            }
            return MetaSearcher::StorageLocationExistResult{};
        };
        ASSERT_EQ(EC_OK,
                  searcher->ReverseRollSlideWindowMatch(
                      request_context_.get(), {601, 602, 603, 604}, 2, out, &policy_, {}, {}, batch_check));
        EXPECT_EQ(1, batch_calls);
        EXPECT_EQ((std::set<std::string>{"tair_601", "tair_602"}), checked_ids);
        EXPECT_EQ(0, per_loc_ordinary_calls);
        ASSERT_EQ(4u, out.size());
        EXPECT_TRUE(out[0]->HasSpecs());
        EXPECT_TRUE(out[1]->HasSpecs());
        EXPECT_FALSE(out[2]->HasSpecs());
        EXPECT_FALSE(out[3]->HasSpecs());
    }

    // 5. ReverseRollSlideWindowMatch tail-window hit only checks the tail window and avoids probing prefix keys.
    {
        CacheLocationMapVector tail_maps(1);
        tail_maps[0].emplace("tair_605", make_tair("tair_605"));
        PropertyMapVector tail_props;
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {605}, tail_maps, tail_props).ec);

        int batch_calls = 0;
        std::set<std::string> checked_ids;
        per_loc_ordinary_calls = 0;
        CacheLocationVector out;
        auto batch_check = [&](const std::vector<const CacheLocation *> &locs) {
            ++batch_calls;
            for (const auto *loc : locs) {
                checked_ids.insert(loc->id());
            }
            return MetaSearcher::StorageLocationExistResult{};
        };
        ASSERT_EQ(EC_OK,
                  searcher->ReverseRollSlideWindowMatch(
                      request_context_.get(), {601, 602, 604, 605}, 2, out, &policy_, {}, {}, batch_check));
        EXPECT_EQ(1, batch_calls);
        EXPECT_EQ((std::set<std::string>{"tair_604", "tair_605"}), checked_ids);
        EXPECT_EQ(0, per_loc_ordinary_calls);
        ASSERT_EQ(4u, out.size());
        EXPECT_FALSE(out[0]->HasSpecs());
        EXPECT_FALSE(out[1]->HasSpecs());
        EXPECT_TRUE(out[2]->HasSpecs());
        EXPECT_TRUE(out[3]->HasSpecs());
    }

    // 6. Writing-only key stops PrefixMatch pre-batching and is skipped by ReverseRollSW without calling Exist;
    // when a candidate window fails Exist, ReverseRollSW shifts left and never re-checks overlapping keys.
    {
        auto writing_tair = std::make_shared<CacheLocation>(
            "tair_606_writing",
            CacheLocationStatus::CLS_WRITING,
            DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL,
            1,
            std::vector<LocationSpec>{LocationSpec("tp0", "tair://storage/tair_606_writing")});
        CacheLocationMapVector extra_maps(1);
        extra_maps[0].emplace("tair_606_writing", writing_tair);
        PropertyMapVector extra_props;
        ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {606}, extra_maps, extra_props).ec);

        // PrefixMatch on {601, 606(WRITING), 602}: stops pre-batch at 606, does NOT probe 602.
        {
            int batch_calls = 0;
            std::set<std::string> checked_ids;
            CacheLocationVector out;
            auto batch_check = [&](const std::vector<const CacheLocation *> &locs) {
                ++batch_calls;
                for (const auto *loc : locs) {
                    checked_ids.insert(loc->id());
                }
                return MetaSearcher::StorageLocationExistResult{};
            };
            ASSERT_EQ(EC_OK,
                      searcher->PrefixMatch(
                          request_context_.get(), {601, 606, 602}, BlockMask{}, out, &policy_, {}, {}, batch_check));
            EXPECT_EQ(1, batch_calls);
            EXPECT_EQ((std::set<std::string>{"tair_601"}), checked_ids);
            EXPECT_EQ(1u, out.size());
        }

        // ReverseRollSW (sw_size=2) on {601, 602, 604, 605, 606(WRITING)}:
        // - Skips [605, 606] purely in memory (0 Exist calls for 606).
        // - Probes [604, 605] -> tair_605 missing -> shifts left to [602, 604] -> only probes tair_602 (not 604!).
        {
            int batch_calls = 0;
            std::vector<std::string> checked_sequence;
            pruned_keys.clear();
            CacheLocationVector out;
            auto batch_check = [&](const std::vector<const CacheLocation *> &locs) {
                ++batch_calls;
                MetaSearcher::StorageLocationExistResult res;
                for (const auto *loc : locs) {
                    checked_sequence.push_back(loc->id());
                    if (loc->id() == "tair_605") {
                        res.missing.insert(loc);
                    }
                }
                return res;
            };
            ASSERT_EQ(EC_OK,
                      searcher->ReverseRollSlideWindowMatch(
                          request_context_.get(), {601, 602, 604, 605, 606}, 2, out, &policy_, {}, {}, batch_check));
            EXPECT_EQ(2, batch_calls);
            // 604 must be checked only once despite overlapping between [604, 605] and [602, 604].
            EXPECT_EQ((std::vector<std::string>{"tair_604", "tair_605", "tair_602"}), checked_sequence);
            EXPECT_EQ((std::vector<int64_t>{605}), pruned_keys);
            ASSERT_EQ(5u, out.size());
            EXPECT_FALSE(out[0]->HasSpecs());
            EXPECT_TRUE(out[1]->HasSpecs());
            EXPECT_TRUE(out[2]->HasSpecs());
            EXPECT_FALSE(out[3]->HasSpecs());
            EXPECT_FALSE(out[4]->HasSpecs());
        }
    }
}

TEST_F(MetaSearcherTest, UnknownStorageExistenceSkipsHitAndPrune) {
    std::vector<int64_t> pruned_keys;
    std::vector<std::vector<std::string>> pruned_loc_ids;
    auto searcher = std::make_shared<MetaSearcher>(
        meta_indexer_,
        [](const CacheLocation &) { return true; },
        [&](const std::vector<int64_t> &keys,
            const std::vector<std::vector<std::string>> &loc_ids,
            const std::vector<std::vector<std::string>> &,
            bool) {
            pruned_keys.insert(pruned_keys.end(), keys.begin(), keys.end());
            pruned_loc_ids.insert(pruned_loc_ids.end(), loc_ids.begin(), loc_ids.end());
        });

    auto make_loc = [](const std::string &id, DataStorageType type, const std::string &uri) {
        return std::make_shared<CacheLocation>(
            id, CacheLocationStatus::CLS_SERVING, type, 1, std::vector<LocationSpec>{LocationSpec("tp0", uri)});
    };

    CacheLocationMapVector maps(3);
    maps[0].emplace("tair_701", make_loc("tair_701", DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "tair://s/701"));
    maps[1].emplace("tair_702", make_loc("tair_702", DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "tair://s/702"));
    maps[1].emplace("hf3fs_702", make_loc("hf3fs_702", DataStorageType::DATA_STORAGE_TYPE_HF3FS, "hf3fs://f/702"));
    maps[2].emplace("tair_703", make_loc("tair_703", DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, "tair://s/703"));
    PropertyMapVector props;
    ASSERT_EQ(EC_OK, meta_indexer_->Put(request_context_.get(), {701, 702, 703}, maps, props).ec);

    auto mark_all_tair_unknown = [](const std::vector<const CacheLocation *> &locs) {
        MetaSearcher::StorageLocationExistResult res;
        for (const auto *loc : locs) {
            if (loc->type() == DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) {
                res.unknown.insert(loc);
            }
        }
        return res;
    };

    // 1. BatchGetBestLocation: unknown Tair replicas neither hit nor prune; key 702 falls back to hf3fs_702.
    {
        pruned_keys.clear();
        pruned_loc_ids.clear();
        CacheLocationVector out;
        ASSERT_EQ(EC_OK,
                  searcher->BatchGetBestLocation(
                      request_context_.get(), {701, 702, 703}, out, &policy_, {}, {}, mark_all_tair_unknown));
        ASSERT_EQ(3u, out.size());
        EXPECT_FALSE(out[0]->HasSpecs());
        ASSERT_TRUE(out[1]->HasSpecs());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_HF3FS, out[1]->type());
        EXPECT_FALSE(out[2]->HasSpecs());
        EXPECT_TRUE(pruned_keys.empty());
    }

    // 2. PrefixMatch (including tail prune triggered by a confirmed missing replica):
    // key 702 has confirmed missing tair_702 (pruned) + present hf3fs_702 (hit); keys 701 & 703 are unknown (not
    // pruned).
    {
        pruned_keys.clear();
        pruned_loc_ids.clear();
        CacheLocationVector out;
        auto check_fn = [](const std::vector<const CacheLocation *> &locs) {
            MetaSearcher::StorageLocationExistResult res;
            for (const auto *loc : locs) {
                if (loc->id() == "tair_702") {
                    res.missing.insert(loc);
                } else if (loc->type() == DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL) {
                    res.unknown.insert(loc);
                }
            }
            return res;
        };
        ASSERT_EQ(EC_OK,
                  searcher->PrefixMatch(
                      request_context_.get(), {702, 701, 703}, BlockMask{}, out, &policy_, {}, {}, check_fn));
        ASSERT_EQ(1u, out.size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_HF3FS, out[0]->type());
        EXPECT_EQ((std::vector<int64_t>{702}), pruned_keys);
        EXPECT_EQ((std::vector<std::vector<std::string>>{{"tair_702"}}), pruned_loc_ids);
    }

    // 3. ReverseRollSlideWindowMatch: unknown Tair replicas prevent a false hit and never prune.
    {
        pruned_keys.clear();
        pruned_loc_ids.clear();
        CacheLocationVector out;
        ASSERT_EQ(EC_OK,
                  searcher->ReverseRollSlideWindowMatch(
                      request_context_.get(), {701, 702, 703}, 2, out, &policy_, {}, {}, mark_all_tair_unknown));
        ASSERT_EQ(3u, out.size());
        EXPECT_FALSE(out[0]->HasSpecs());
        EXPECT_FALSE(out[1]->HasSpecs());
        EXPECT_FALSE(out[2]->HasSpecs());
        EXPECT_TRUE(pruned_keys.empty());
    }

    // 4. BatchGetBestLocationByBackend: unknown Tair replicas neither hit nor prune; hf3fs_702 still hits.
    {
        pruned_keys.clear();
        pruned_loc_ids.clear();
        LocationsPerKey out;
        std::vector<BackendSelector> selectors = {
            {DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
            {DataStorageType::DATA_STORAGE_TYPE_HF3FS, LocationSelectStrategy::LSS_WEIGHTED_RANDOM},
        };
        ASSERT_EQ(EC_OK,
                  searcher->BatchGetBestLocationByBackend(request_context_.get(),
                                                          {701, 702, 703},
                                                          out,
                                                          &policy_,
                                                          selectors,
                                                          {},
                                                          BlockMask{},
                                                          {},
                                                          mark_all_tair_unknown));
        ASSERT_EQ(3u, out.size());
        EXPECT_TRUE(out[0].empty());
        ASSERT_EQ(1u, out[1].size());
        EXPECT_EQ(DataStorageType::DATA_STORAGE_TYPE_HF3FS, out[1][0]->type());
        EXPECT_TRUE(out[2].empty());
        EXPECT_TRUE(pruned_keys.empty());
    }
}
