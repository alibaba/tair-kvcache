#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/master/common/cache/advanced_cache.h"
#include "src/master/common/env_util.h"
#include "src/master/common/request_context.h"
#include "src/master/common/standard_uri.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_cache_sizing.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_async_redis_backend.h"
#include "src/master/meta/meta_dummy_backend.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_redis_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/meta/test/meta_storage_backend_test_base.h"
#include "src/master/meta/types.h"

namespace kv_cache_manager {

namespace {

class MemoryPrimaryBackup : public MetaLocalBackend {
public:
    MOCK_METHOD(std::vector<ErrorCode>,
                Put,
                (RequestContext *, const KeyTypeVec &, const CacheLocationMapVector &, const PropertyMapVector &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                Put,
                (RequestContext *,
                 const KeyTypeVec &,
                 const CacheLocationMapVector &,
                 const PropertyMapVector &,
                 const std::vector<ErrorCode> &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                Upsert,
                (RequestContext *, const KeyTypeVec &, const CacheLocationMapVector &, const PropertyMapVector &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                Upsert,
                (RequestContext *,
                 const KeyTypeVec &,
                 const CacheLocationMapVector &,
                 const PropertyMapVector &,
                 const std::vector<ErrorCode> &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                ForceUpsert,
                (RequestContext *, const KeyTypeVec &, const CacheLocationMapVector &, const PropertyMapVector &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>, Delete, (RequestContext *, const KeyTypeVec &), (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>, ForceDelete, (RequestContext *, const KeyTypeVec &), (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                Delete,
                (RequestContext *, const KeyTypeVec &, const std::vector<ErrorCode> &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                DeleteLocations,
                (RequestContext *, const KeyTypeVec &, const LocationIdsPerKey &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                DeleteLocations,
                (RequestContext *, const KeyTypeVec &, const LocationIdsPerKey &, const std::vector<ErrorCode> &),
                (noexcept, override));
    MOCK_METHOD(std::vector<ErrorCode>,
                DeleteLocationsForMaintenance,
                (RequestContext *, const KeyTypeVec &, const LocationIdsPerKey &, const std::vector<ErrorCode> &),
                (noexcept, override));
    MOCK_METHOD(bool, Sync, (const KeyTypeVec &), (noexcept, override));
    MOCK_METHOD(bool, SyncAll, (), (noexcept, override));
};

class PausedRecoverBackend : public MetaLocalBackend {
public:
    PausedRecoverBackend(std::shared_future<void> resume, int snapshots)
        : remaining_(snapshots), resume_(std::move(resume)) {}

    std::vector<ErrorCode> Get(RequestContext *ctx,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &locations,
                               PropertyMapVector &properties) noexcept override {
        std::vector<ErrorCode> results = MetaLocalBackend::Get(ctx, keys, locations, properties);
        const int remaining = remaining_.fetch_sub(1);
        if (remaining > 0) {
            if (remaining == 1) {
                snapshot_ready.set_value();
            }
            resume_.wait();
        }
        return results;
    }

    std::promise<void> snapshot_ready;

private:
    std::atomic<int> remaining_;
    std::shared_future<void> resume_;
};

class RejectSecondLocal : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Put(RequestContext *ctx,
                               const KeyTypeVec &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties) noexcept override {
        std::vector<ErrorCode> gate(keys.size(), EC_OK);
        gate[1] = EC_NOSPC;
        return MetaLocalBackend::Put(ctx, keys, locations, properties, gate);
    }
};

class MalformedMetaCacheBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Get(RequestContext *,
                               const KeyTypeVec &,
                               CacheLocationMapVector &out_locations,
                               PropertyMapVector &out_properties) noexcept override {
        out_locations.clear();
        out_properties.clear();
        return {EC_OK};
    }

    std::vector<ErrorCode>
    GetLocations(RequestContext *, const KeyTypeVec &, CacheLocationMapVector &out_locations) noexcept override {
        out_locations.clear();
        return {EC_OK};
    }

    std::vector<ErrorCode>
    GetLocationValues(RequestContext *, const KeyTypeVec &, LocationsPerKey &out_locations) noexcept override {
        out_locations.clear();
        return {EC_OK};
    }

    std::vector<std::vector<ErrorCode>> GetLocations(RequestContext *,
                                                     const KeyTypeVec &,
                                                     const LocationIdsPerKey &,
                                                     LocationsPerKey &out_locations) noexcept override {
        out_locations.clear();
        return {};
    }

    std::vector<std::vector<ErrorCode>>
    GetLocationsWithKeyStatus(RequestContext *,
                              const KeyTypeVec &,
                              const LocationIdsPerKey &,
                              LocationsPerKey &out_locations,
                              std::vector<ErrorCode> &out_key_error_codes) noexcept override {
        out_locations.clear();
        out_key_error_codes = {EC_OK};
        return {};
    }

    std::vector<ErrorCode>
    GetLocationIds(RequestContext *, const KeyTypeVec &, LocationIdsPerKey &out_location_ids) noexcept override {
        out_location_ids.clear();
        return {};
    }

    std::vector<ErrorCode> GetProperties(RequestContext *,
                                         const KeyTypeVec &,
                                         const std::vector<std::string> &,
                                         PropertyMapVector &out_properties) noexcept override {
        out_properties.clear();
        return {EC_OK};
    }

    std::vector<ErrorCode>
    Exists(RequestContext *, const KeyTypeVec &, std::vector<bool> &out_exists) noexcept override {
        out_exists.clear();
        return {EC_OK};
    }
};

class MaintenanceReadFailureBackend : public MetaLocalBackend {
public:
    bool malformed{false};
    std::vector<ErrorCode> GetLocationMapsForMaintenance(RequestContext *,
                                                         const KeyVector &keys,
                                                         CacheLocationMapVector &out) noexcept override {
        out.assign(malformed ? 0 : keys.size(), CacheLocationMap{});
        return std::vector<ErrorCode>(keys.size(), malformed ? EC_OK : EC_ERROR);
    }
};

class RecoverContractCacheBackend : public MetaLocalBackend {
public:
    explicit RecoverContractCacheBackend(std::vector<ErrorCode> put_results = {})
        : put_results_(std::move(put_results)) {}

    std::vector<ErrorCode>
    Exists(RequestContext *, const KeyTypeVec &keys, std::vector<bool> &out_exists) noexcept override {
        out_exists.assign(keys.size(), false);
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode> PutIfAbsent(RequestContext *,
                                       const KeyTypeVec &keys,
                                       const CacheLocationMapVector &,
                                       const PropertyMapVector &,
                                       const std::vector<ErrorCode> &) noexcept override {
        if (!put_results_.empty()) {
            return put_results_;
        }
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

private:
    std::vector<ErrorCode> put_results_;
};

class MalformedPersistentGetBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Get(RequestContext *,
                               const KeyTypeVec &,
                               CacheLocationMapVector &out_locations,
                               PropertyMapVector &out_properties) noexcept override {
        out_locations.clear();
        out_properties.clear();
        return {EC_OK};
    }
};

class ScriptedRecoverPersistentBackend : public MetaLocalBackend {
public:
    ScriptedRecoverPersistentBackend(int scan_failures, int get_failures, bool malformed_get)
        : scan_failures_(scan_failures), get_failures_(get_failures), malformed_get_(malformed_get) {}

    ErrorCode ListKeys(RequestContext *,
                       const std::string &,
                       const int64_t,
                       std::string &out_next_cursor,
                       KeyTypeVec &out_keys) noexcept override {
        scan_thread_ = std::this_thread::get_id();
        EXPECT_TRUE(out_keys.empty());
        EXPECT_TRUE(out_next_cursor.empty());
        ++list_calls_;
        if (list_calls_ <= scan_failures_) {
            out_keys.push_back(-1);
            out_next_cursor = "discard";
            return EC_ERROR;
        }
        out_next_cursor = SCAN_BASE_CURSOR;
        out_keys.push_back(101);
        return EC_OK;
    }

    std::vector<ErrorCode> Get(RequestContext *,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &out_locations,
                               PropertyMapVector &out_properties) noexcept override {
        get_thread_ = std::this_thread::get_id();
        ++get_calls_;
        EXPECT_EQ(KeyTypeVec{101}, keys);
        EXPECT_TRUE(out_locations.empty());
        EXPECT_TRUE(out_properties.empty());
        if (malformed_get_) {
            out_locations.clear();
            out_properties.clear();
            return std::vector<ErrorCode>(keys.size(), EC_OK);
        }
        out_locations.resize(keys.size());
        out_properties.resize(keys.size());
        if (get_calls_ <= get_failures_) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    int list_calls() const { return list_calls_; }
    int get_calls() const { return get_calls_; }

private:
    std::thread::id scan_thread_;
    std::thread::id get_thread_;
    int scan_failures_ = 0;
    int get_failures_ = 0;
    bool malformed_get_ = false;
    int list_calls_ = 0;
    int get_calls_ = 0;
};

class ShardedRecoverBackend : public MetaLocalBackend {
public:
    ErrorCode GetMetaData(FieldMap &metadata) noexcept override {
        metadata[METADATA_PROPERTY_KEY_COUNT] = estimate_;
        return estimate_.empty() ? EC_ERROR : EC_OK;
    }
    ErrorCode GetScanShardCount(int32_t &count) noexcept override {
        count = shards_(++checks_);
        return count < 0 ? EC_TIMEOUT : EC_OK;
    }
    ErrorCode ListKeysInShard(RequestContext *ctx,
                              int32_t shard,
                              const std::string &cursor,
                              int64_t limit,
                              std::string &next,
                              KeyTypeVec &keys) noexcept override {
        EXPECT_EQ(nullptr, ctx);
        EXPECT_TRUE(next.empty() && keys.empty());
        if (limit == 1) {
            EXPECT_EQ(0, shard);
            EXPECT_EQ(SCAN_BASE_CURSOR, cursor);
            ++probes_;
            return probe_ec_;
        }
        EXPECT_EQ(2, limit);
        ++pages_;
        next = SCAN_BASE_CURSOR;
        keys = {shard + 1};
        return page_ ? page_(shard, cursor, next, keys) : EC_OK;
    }
    std::vector<ErrorCode> Get(RequestContext *ctx,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &locations,
                               PropertyMapVector &properties) noexcept override {
        EXPECT_EQ(1u, keys.size());
        std::vector<ErrorCode> results = MetaLocalBackend::Get(ctx, keys, locations, properties);
        return read_ && !keys.empty() && !read_(keys.front()) ? std::vector<ErrorCode>{EC_ERROR} : std::move(results);
    }

private:
    std::function<int32_t(int)> shards_ = [](int) { return 4; };
    std::function<ErrorCode(int32_t, const std::string &, std::string &, KeyTypeVec &)> page_;
    std::function<bool(KeyType)> read_;
    std::string estimate_ = "8";
    ErrorCode probe_ec_ = EC_OK;
    int probes_ = 0;
    std::atomic<int> checks_{0}, pages_{0};
};

class FlakyRecoverCacheBackend : public RecoverContractCacheBackend {
public:
    explicit FlakyRecoverCacheBackend(int put_failures) : put_failures_(put_failures) {}

    std::vector<ErrorCode> PutIfAbsent(RequestContext *,
                                       const KeyTypeVec &keys,
                                       const CacheLocationMapVector &,
                                       const PropertyMapVector &,
                                       const std::vector<ErrorCode> &) noexcept override {
        ++put_calls_;
        return std::vector<ErrorCode>(keys.size(), put_calls_ <= put_failures_ ? EC_ERROR : EC_OK);
    }

    int put_calls() const { return put_calls_; }

private:
    int put_failures_ = 0;
    int put_calls_ = 0;
};

class MalformedPersistentWriteBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Put(RequestContext *,
                               const KeyTypeVec &,
                               const CacheLocationMapVector &,
                               const PropertyMapVector &) noexcept override {
        return {EC_OK};
    }

    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyTypeVec &,
                                  const CacheLocationMapVector &,
                                  const PropertyMapVector &) noexcept override {
        return {EC_OK};
    }

    std::vector<ErrorCode> Delete(RequestContext *, const KeyTypeVec &) noexcept override { return {EC_OK}; }

    std::vector<ErrorCode>
    DeleteLocations(RequestContext *, const KeyTypeVec &, const LocationIdsPerKey &) noexcept override {
        return {EC_OK};
    }
};

class WellFormedPersistentWriteBackend : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Put(RequestContext *,
                               const KeyTypeVec &keys,
                               const CacheLocationMapVector &,
                               const PropertyMapVector &) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &,
                                  const PropertyMapVector &) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode> Delete(RequestContext *, const KeyTypeVec &keys) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode>
    DeleteLocations(RequestContext *, const KeyTypeVec &keys, const LocationIdsPerKey &) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }
};

class MalformedCacheWriteBackend : public MetaLocalBackend {
public:
    ErrorCode CheckWriteCapacity(KeyType, const CacheLocationMap &, const PropertyMap &, bool) noexcept override {
        return EC_OK;
    }

    std::vector<ErrorCode> Put(RequestContext *,
                               const KeyTypeVec &,
                               const CacheLocationMapVector &,
                               const PropertyMapVector &,
                               const std::vector<ErrorCode> &) noexcept override {
        return {EC_OK};
    }

    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyTypeVec &,
                                  const CacheLocationMapVector &,
                                  const PropertyMapVector &,
                                  const std::vector<ErrorCode> &) noexcept override {
        return {EC_OK};
    }

    std::vector<ErrorCode>
    Delete(RequestContext *, const KeyTypeVec &, const std::vector<ErrorCode> &) noexcept override {
        return {EC_OK};
    }

    std::vector<ErrorCode> DeleteLocations(RequestContext *,
                                           const KeyTypeVec &,
                                           const LocationIdsPerKey &,
                                           const std::vector<ErrorCode> &) noexcept override {
        return {EC_OK};
    }
};

class MixedDeletePersistentBackend : public WellFormedPersistentWriteBackend {
public:
    std::vector<ErrorCode> Delete(RequestContext *, const KeyTypeVec &keys) noexcept override {
        std::vector<ErrorCode> results(keys.size(), EC_OK);
        if (!results.empty()) {
            results.front() = EC_ERROR;
        }
        return results;
    }
};

class PassthroughDeleteCacheBackend : public RecoverContractCacheBackend {
public:
    std::vector<ErrorCode>
    Delete(RequestContext *, const KeyTypeVec &, const std::vector<ErrorCode> &previous_error_codes) noexcept override {
        return previous_error_codes;
    }
};

class FailOnceWholeKeyDeleteBackend : public MetaDummyBackend {
public:
    void FailNextDelete() { fail_next_delete_ = true; }

    std::vector<ErrorCode> Delete(RequestContext *request_context, const KeyTypeVec &keys) noexcept override {
        if (fail_next_delete_) {
            fail_next_delete_ = false;
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        return MetaDummyBackend::Delete(request_context, keys);
    }

private:
    bool fail_next_delete_ = false;
};

// Models the async Redis visibility contract without a live Redis process:
// writes are accepted immediately, reads see only explicitly drained writes.
class DeferredRecoverPersistentBackend : public MetaLocalBackend {
public:
    using MetaLocalBackend::Delete;
    using MetaLocalBackend::Upsert;

    std::vector<ErrorCode> Get(RequestContext *ctx,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &locations,
                               PropertyMapVector &properties) noexcept override {
        full_get_keys.push_back(keys);
        return MetaLocalBackend::Get(ctx, keys, locations, properties);
    }

    std::vector<std::vector<ErrorCode>> GetLocationsForMaintenance(RequestContext *ctx,
                                                                   const KeyTypeVec &keys,
                                                                   const LocationIdsPerKey &ids,
                                                                   LocationsPerKey &locations) noexcept override {
        ++target_get_calls;
        return MetaLocalBackend::GetLocationsForMaintenance(ctx, keys, ids, locations);
    }

    std::vector<ErrorCode> GetLocationIdsForMaintenance(RequestContext *ctx,
                                                        const KeyTypeVec &keys,
                                                        LocationIdsPerKey &ids) noexcept override {
        ++id_get_calls;
        return MetaLocalBackend::GetLocationIdsForMaintenance(ctx, keys, ids);
    }

    std::vector<ErrorCode> Delete(RequestContext *, const KeyTypeVec &keys) noexcept override {
        if (delete_error != EC_OK) {
            return std::vector<ErrorCode>(keys.size(), delete_error);
        }
        writes.push_back({true, keys, {}, {}});
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyTypeVec &keys,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties) noexcept override {
        writes.push_back({false, keys, locations, properties});
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    bool Sync(const KeyTypeVec &) noexcept override {
        ++sync_calls;
        return false; // a new write must not wait for the deferred deletion
    }

    void Drain() {
        for (const auto &write : writes) {
            const auto results = write.is_delete
                                     ? MetaLocalBackend::Delete(nullptr, write.keys)
                                     : MetaLocalBackend::Upsert(nullptr, write.keys, write.locations, write.properties);
            for (const ErrorCode ec : results) {
                EXPECT_TRUE(ec == EC_OK || ec == EC_NOENT);
            }
        }
        writes.clear();
    }

    struct Write {
        bool is_delete;
        KeyTypeVec keys;
        CacheLocationMapVector locations;
        PropertyMapVector properties;
    };
    std::vector<Write> writes;
    ErrorCode delete_error = EC_OK;
    int sync_calls = 0;
    int target_get_calls = 0;
    int id_get_calls = 0;
    std::vector<KeyTypeVec> full_get_keys;
};

class RecoverFailureLocal : public MetaLocalBackend {
public:
    using MetaLocalBackend::Delete;

    std::vector<ErrorCode>
    Delete(RequestContext *ctx, const KeyTypeVec &keys, const std::vector<ErrorCode> &gate) noexcept override {
        if (fail_delete) {
            return std::vector<ErrorCode>(keys.size(), EC_ERROR);
        }
        return MetaLocalBackend::Delete(ctx, keys, gate);
    }

    std::vector<ErrorCode> Get(RequestContext *ctx,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &locations,
                               PropertyMapVector &properties) noexcept override {
        if (fail_reads) {
            locations.assign(keys.size(), {});
            properties.assign(keys.size(), {});
            return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
        }
        return MetaLocalBackend::Get(ctx, keys, locations, properties);
    }

    std::vector<ErrorCode>
    Exists(RequestContext *ctx, const KeyTypeVec &keys, std::vector<bool> &exists) noexcept override {
        if (fail_reads) {
            exists.assign(keys.size(), false);
            return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
        }
        return MetaLocalBackend::Exists(ctx, keys, exists);
    }

    bool fail_delete = false;
    bool fail_reads = false;
};

class PartialFillFailureBackend : public DeferredRecoverPersistentBackend {
public:
    std::vector<ErrorCode> Get(RequestContext *ctx,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &locations,
                               PropertyMapVector &properties) noexcept override {
        auto results = DeferredRecoverPersistentBackend::Get(ctx, keys, locations, properties);
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == failed_key) {
                results[i] = EC_TIMEOUT;
                locations[i].clear();
                properties[i].clear();
            }
        }
        return results;
    }
    KeyType failed_key = 0;
};

class FinishRecoveryDuringExistsLocal : public MetaLocalBackend {
public:
    std::vector<ErrorCode>
    Exists(RequestContext *ctx, const KeyTypeVec &keys, std::vector<bool> &exists) noexcept override {
        auto results = MetaLocalBackend::Exists(ctx, keys, exists);
        finish_recovery();
        return results;
    }
    std::function<void()> finish_recovery;
};

struct BackendLifecycleCalls {
    ErrorCode open_result = EC_OK;
    int open_calls = 0;
    int close_calls = 0;
};

class LifecycleMetaLocalBackend : public MetaLocalBackend {
public:
    explicit LifecycleMetaLocalBackend(std::shared_ptr<BackendLifecycleCalls> calls) : calls_(std::move(calls)) {}

    ErrorCode Open() noexcept override {
        ++calls_->open_calls;
        return calls_->open_result;
    }

    ErrorCode Close() noexcept override {
        ++calls_->close_calls;
        return EC_OK;
    }

private:
    std::shared_ptr<BackendLifecycleCalls> calls_;
};

class RecordingReclaimBackend : public MetaLocalBackend {
public:
    explicit RecordingReclaimBackend(const KeyType key,
                                     const int64_t lookup_timestamp = 0,
                                     const ErrorCode lookup_result = EC_OK)
        : key_(key), lookup_timestamp_(lookup_timestamp), lookup_result_(lookup_result) {}

    ErrorCode SampleReclaimCandidates(RequestContext *,
                                      int64_t count,
                                      ReclaimCandidateVector &out_candidates,
                                      bool require_read_success) noexcept override {
        ++calls_;
        read_modes.push_back(require_read_success);
        out_candidates.clear();
        if (count > 0) {
            out_candidates.push_back({key_, key_ * 10});
        }
        return EC_OK;
    }

    ErrorCode SampleReclaimPartition(RequestContext *context,
                                     int64_t count,
                                     ReclaimCandidateVector &out,
                                     bool strict,
                                     ReclaimShardPartition partition) noexcept override {
        last_partition = partition;
        return SampleReclaimCandidates(context, count, out, strict);
    }
    ReclaimShardPartition last_partition;

    int calls() const { return calls_; }
    std::vector<bool> read_modes;
    int timestamp_lookup_calls() const { return timestamp_lookup_calls_; }

    std::vector<ErrorCode> GetLastAccessTimesForMaintenance(
        RequestContext *, const KeyTypeVec &keys, std::vector<int64_t> &out_last_access_times) noexcept override {
        ++timestamp_lookup_calls_;
        out_last_access_times.assign(keys.size(), lookup_timestamp_);
        return std::vector<ErrorCode>(keys.size(), lookup_result_);
    }

private:
    KeyType key_;
    int64_t lookup_timestamp_;
    ErrorCode lookup_result_;
    int calls_ = 0;
    int timestamp_lookup_calls_ = 0;
};

} // namespace

class MetaStorageBackendManagerTest : public TESTBASE {
public:
    void SetUp() override { request_context_ = std::make_shared<RequestContext>("test_trace_id"); }

    // Build a dual-backend config URI with persistent=dummy (file-backed) so
    // the test does not depend on a running redis service. The dummy backend
    // persists to `path` which is cleaned up between test cases via
    // GetPrivateTestRuntimeDataPath().
    std::shared_ptr<MetaStorageBackendConfig> MakeDualConfig(const std::string &path) {
        auto config = std::make_shared<MetaStorageBackendConfig>();
        // storage_type must be "cached" so that Init enters the dual-backend
        // code path which parses persistent_type/cache_type from the URI.
        config->SetStorageType(META_CACHED_BACKEND_TYPE_STR);
        config->SetStorageUri("file://" + path + "?persistent_type=dummy&cache_type=local");
        return config;
    }

    std::shared_ptr<MetaStorageBackendConfig> MakeSingleConfig(const std::string &path) {
        auto config = std::make_shared<MetaStorageBackendConfig>();
        config->SetStorageType(META_DUMMY_BACKEND_TYPE_STR);
        config->SetStorageUri("file://" + path);
        return config;
    }

    // Construct a single-location CacheLocation with id/uri wired up so the
    // round-trip through JSON can be asserted.
    static CacheLocationConstPtr MakeLocation(const std::string &id, const std::string &uri) {
        auto loc = std::make_shared<CacheLocation>();
        loc->set_id(id);
        loc->set_status(CacheLocationStatus::CLS_SERVING);
        loc->set_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        loc->set_spec_size(1);
        std::vector<LocationSpec> specs;
        specs.emplace_back("default", uri);
        loc->set_location_specs(std::move(specs));
        return loc;
    }

    // Build a BatchMetaData for every key in `keys` with one location each.
    // Populates both batch_locations (to exercise BuildEffectiveFieldMaps) and
    // a block-level property so the Put path touches both code branches.
    static BatchMetaData MakeBatch(const KeyVector &keys) {
        BatchMetaData batch;
        batch.batch_keys = keys;
        batch.batch_indexs.reserve(keys.size());
        batch.batch_locations.resize(keys.size());
        batch.batch_properties.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            batch.batch_indexs.emplace_back(static_cast<int32_t>(i));
            const std::string loc_id = "loc_" + std::to_string(keys[i]);
            batch.batch_locations[i].emplace(loc_id, MakeLocation(loc_id, "uri_" + std::to_string(keys[i])));
            batch.batch_properties[i]["p0"] = "p0_" + std::to_string(keys[i]);
        }
        return batch;
    }

    // Mirror MetaStorageBackendManager::BuildEffectiveFieldMaps for tests that
    // bypass the manager and write straight to persistent_backend_. Without
    // this merge the persistent side would only carry block-level properties
    // and later GetLocations fallbacks would find no location fields -> the
    // caller's map::at on the returned CacheLocationMapVector would throw.
    static void SerializeLocationsIntoProperties(BatchMetaData &batch) {
        if (batch.batch_locations.empty()) {
            return;
        }
        if (batch.batch_properties.empty()) {
            batch.batch_properties.resize(batch.batch_keys.size());
        }
        for (size_t i = 0; i < batch.batch_keys.size(); ++i) {
            for (const auto &[loc_id, loc_ptr] : batch.batch_locations[i]) {
                if (!loc_ptr)
                    continue;
                batch.batch_properties[i][PROPERTY_LOCATION_PREFIX + loc_ptr->id()] = loc_ptr->ToJsonString();
            }
        }
    }

    static void WaitRunning(MetaStorageBackendManager &mgr) {
        ASSERT_NE(nullptr, mgr.recoverer_);
        mgr.recoverer_->Wait();
        ASSERT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
    }

protected:
    void InitRecoveringPair(MetaStorageBackendManager &mgr,
                            std::unique_ptr<MetaLocalBackend> persistent,
                            bool memory_primary,
                            std::unique_ptr<MetaLocalBackend> local = std::make_unique<MetaLocalBackend>()) {
        auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        // Keep 2 MiB per shard independently of the test host.
        config->SetStorageUri("local://?capacity=16&num_shard_bits=3");
        ASSERT_EQ(EC_OK, persistent->Init("maintenance_recover", config));
        ASSERT_EQ(EC_OK, persistent->Open());
        ASSERT_EQ(EC_OK, local->Init("maintenance_recover", config));
        ASSERT_EQ(EC_OK, local->Open());
        mgr.persistent_backend_ = std::move(persistent);
        mgr.cache_backend_ = std::move(local);
        mgr.memory_primary_ = memory_primary;
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
        mgr.opened_ = true;
    }

    MemoryPrimaryBackup *
    InitMemoryPrimary(MetaStorageBackendManager &mgr,
                      std::unique_ptr<MetaLocalBackend> local = std::make_unique<MetaLocalBackend>()) {
        auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        auto backup = std::make_unique<testing::NiceMock<MemoryPrimaryBackup>>();
        auto *raw = backup.get();
        EXPECT_EQ(EC_OK, local->Init("test", config));
        EXPECT_EQ(EC_OK, local->Open());
        EXPECT_EQ(EC_OK, backup->Init("test", config));
        EXPECT_EQ(EC_OK, backup->Open());
        ON_CALL(*raw, Sync(_)).WillByDefault(Return(true));
        ON_CALL(*raw, SyncAll()).WillByDefault(Return(true));
        mgr.cache_backend_ = std::move(local);
        mgr.persistent_backend_ = std::move(backup);
        mgr.memory_primary_ = true;
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        mgr.opened_ = true;
        return raw;
    }

    std::shared_ptr<RequestContext> request_context_;
};

TEST_F(MetaStorageBackendManagerTest, TestBackendMetrics) {
    {
        SCOPED_TRACE("single local backend");
        std::shared_ptr<MetaStorageBackendConfig> config =
            std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_OK, mgr.Init("test", config));
        ASSERT_EQ(EC_OK, mgr.Open());
        size_t growth = 0;
        EXPECT_FALSE(mgr.EstimateRecoveryGrowth(nullptr, {11}, {{{"target", MakeLocation("target", "uri")}}}, growth));
        const size_t initial_usage = mgr.GetMemUsage();
        EXPECT_EQ(0u, initial_usage);
        EXPECT_EQ(INT64_MAX, mgr.GetOldestAccessTime());

        BatchMetaData batch = MakeBatch({11});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Put(request_context_.get(), batch));
        const size_t usage_after_put = mgr.GetMemUsage();
        EXPECT_GT(usage_after_put, 0u);
        EXPECT_LT(mgr.GetOldestAccessTime(), INT64_MAX);
        EXPECT_EQ(mgr.persistent_backend_->GetOldestAccessTime(), mgr.GetOldestAccessTime());

        batch.batch_locations[0]["loc_11"] = MakeLocation("loc_11", std::string(1024, 'x'));
        batch.batch_locations[0]["loc_other"] = MakeLocation("loc_other", "uri_other");
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Upsert(request_context_.get(), batch));
        EXPECT_GT(mgr.GetMemUsage(), usage_after_put);

        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Delete(request_context_.get(), {11}));
        EXPECT_EQ(initial_usage, mgr.GetMemUsage());
        EXPECT_EQ(INT64_MAX, mgr.GetOldestAccessTime());
        EXPECT_EQ(EC_OK, mgr.Close());
        EXPECT_EQ(0u, mgr.GetMemUsage());
        EXPECT_EQ(INT64_MAX, mgr.GetOldestAccessTime());
    }
    {
        SCOPED_TRACE("cached backend");
        std::shared_ptr<MetaStorageBackendConfig> config = MakeDualConfig(GetPrivateTestRuntimeDataPath());
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_OK, mgr.Init("test", config));
        ASSERT_EQ(EC_OK, mgr.Open());
        WaitRunning(mgr);

        BatchMetaData batch = MakeBatch({11});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Put(request_context_.get(), batch));
        EXPECT_EQ(0u, mgr.persistent_backend_->GetMemUsage());
        const size_t cache_usage = mgr.cache_backend_->GetMemUsage();
        EXPECT_GT(cache_usage, 0u);
        EXPECT_EQ(cache_usage, mgr.GetMemUsage());
        EXPECT_LT(mgr.GetOldestAccessTime(), INT64_MAX);
        EXPECT_EQ(mgr.cache_backend_->GetOldestAccessTime(), mgr.GetOldestAccessTime());
        EXPECT_EQ(EC_OK, mgr.Close());
        EXPECT_EQ(0u, mgr.GetMemUsage());
        EXPECT_EQ(INT64_MAX, mgr.GetOldestAccessTime());
    }
    {
        SCOPED_TRACE("sum both backends");
        MetaStorageBackendManager mgr;
        MemoryPrimaryBackup &backup = *InitMemoryPrimary(mgr);
        const size_t cache_bucket_usage = mgr.cache_backend_->GetMemUsage();
        BatchMetaData persistent_batch = MakeBatch({11});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  backup.MetaLocalBackend::Put(request_context_.get(),
                                               persistent_batch.batch_keys,
                                               persistent_batch.batch_locations,
                                               persistent_batch.batch_properties));
        BatchMetaData cache_batch = MakeBatch({12});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->Put(request_context_.get(),
                                          cache_batch.batch_keys,
                                          cache_batch.batch_locations,
                                          cache_batch.batch_properties));
        const size_t persistent_usage = mgr.persistent_backend_->GetMemUsage();
        const size_t cache_usage = mgr.cache_backend_->GetMemUsage();
        ASSERT_GT(persistent_usage, 0u);
        ASSERT_GT(cache_usage, 0u);
        EXPECT_EQ(persistent_usage + cache_usage, mgr.GetMemUsage());
        const int64_t persistent_oldest = mgr.persistent_backend_->GetOldestAccessTime();
        const int64_t cache_oldest = mgr.cache_backend_->GetOldestAccessTime();
        ASSERT_LT(persistent_oldest, INT64_MAX);
        ASSERT_LT(cache_oldest, INT64_MAX);
        EXPECT_EQ(std::min(persistent_oldest, cache_oldest), mgr.GetOldestAccessTime());
        EXPECT_EQ(1u, backup.TouchKeysForMaintenance({11}));
        EXPECT_EQ(std::min(backup.GetOldestAccessTime(), cache_oldest), mgr.GetOldestAccessTime());

        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->Delete(request_context_.get(), {12}));
        EXPECT_EQ(persistent_usage + cache_bucket_usage, mgr.GetMemUsage());
        EXPECT_EQ(backup.GetOldestAccessTime(), mgr.GetOldestAccessTime());
        EXPECT_EQ(EC_OK, mgr.Close());
        EXPECT_EQ(0u, mgr.GetMemUsage());
        EXPECT_EQ(INT64_MAX, mgr.GetOldestAccessTime());
    }
    {
        SCOPED_TRACE("empty metrics backends");
        MetaStorageBackendManager mgr;
        MetaLocalBackend local;
        MetaRedisBackend redis;
        MetaAsyncRedisBackend async_redis;
        MetaDummyBackend dummy;
        EXPECT_EQ(0u, mgr.GetMemUsage());
        EXPECT_EQ(0u, local.GetMemUsage());
        EXPECT_EQ(0u, redis.GetMemUsage());
        EXPECT_EQ(0u, async_redis.GetMemUsage());
        EXPECT_EQ(0u, dummy.GetMemUsage());
        mgr.persistent_backend_ = std::make_unique<MetaRedisBackend>();
        EXPECT_EQ(INT64_MAX, mgr.GetOldestAccessTime());
        EXPECT_EQ(INT64_MAX, local.GetOldestAccessTime());
        EXPECT_EQ(INT64_MAX, redis.GetOldestAccessTime());
        EXPECT_EQ(INT64_MAX, async_redis.GetOldestAccessTime());
        EXPECT_EQ(INT64_MAX, dummy.GetOldestAccessTime());
    }
}

TEST_F(MetaStorageBackendManagerTest, TestCachedStorageDefaults) {
    auto config = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
    const std::string uri = "redis://localhost:6379/?db=4&cluster_name=test";
    const std::string options = "&timeout_ms=1000&retry_count=3&capacity=auto&num_shard_bits=auto&sample_times=1024"
                                "&persistent_type=async_redis&cache_type=local&async_queue_count=64"
                                "&async_max_batch=204800&async_max_size=204800&async_enqueue_timeout_ms=10"
                                "&async_wait_us=1000000";
    const auto expected = ResolveMetaCacheSizing(StandardUri(uri + options), nullptr, ReadHostMemoryBytes());
    ASSERT_TRUE(expected);
    for (const auto &storage_uri : {uri, uri + options}) {
        SCOPED_TRACE(storage_uri);
        config->SetStorageUri(storage_uri);
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_OK, mgr.Init("test", config));
        auto *local = dynamic_cast<MetaLocalBackend *>(mgr.cache_backend_.get());
        ASSERT_NE(nullptr, local);
        EXPECT_EQ(expected->EffectiveCapacityBytes(), local->cache_->GetCapacity());
        EXPECT_EQ((1u << expected->shard_bits) - 1, local->shard_mask_);
        EXPECT_EQ(1024, local->sample_times_);
        auto *redis = dynamic_cast<MetaAsyncRedisBackend *>(mgr.persistent_backend_.get());
        ASSERT_NE(nullptr, redis);
        EXPECT_EQ(64, redis->queue_count_);
        EXPECT_EQ(204800, redis->max_batch_size_);
        EXPECT_EQ(204800, redis->queue_max_size_);
        EXPECT_EQ(10, redis->enqueue_timeout_ms_);
        EXPECT_EQ(1000000, redis->batch_wait_timeout_us_);
        EXPECT_EQ(1000, redis->timeout_ms_);
        auto client = redis->CreateRedisClient();
        ASSERT_NE(nullptr, client);
        EXPECT_EQ(1000, client->timeout_ms_);
        EXPECT_EQ(3, client->retry_count_);
    }
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryConfigValidationAndForwarding) {
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    config->SetMemoryPrimary(true);
    MetaStorageBackendManager single;
    EXPECT_EQ(EC_BADARGS, single.Init("test", config));
    config->SetStorageType(META_CACHED_BACKEND_TYPE_STR);
    config->SetStorageUri("redis://localhost:6379/?persistent_type=redis&cache_type=local");
    MetaStorageBackendManager sync_redis;
    EXPECT_EQ(EC_BADARGS, sync_redis.Init("test", config));
    config->SetStorageUri("redis://localhost:6379/?persistent_type=async_redis&cache_type=local");
    config->SetForceDeletingAsyncEnqueue(false);
    MetaStorageBackendManager valid;
    ASSERT_EQ(EC_OK, valid.Init("test", config));
    EXPECT_TRUE(valid.IsMemoryPrimary());
    EXPECT_FALSE(valid.force_deleting_async_enqueue_);
    auto *backup = dynamic_cast<MetaAsyncRedisBackend *>(valid.persistent_backend_.get());
    ASSERT_NE(nullptr, backup);
    EXPECT_TRUE(backup->memory_primary_);
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryWritesCommitLocalBeforeFailedBackup) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    auto batch = MakeBatch({11});
    EXPECT_CALL(*backup, Put(_, KeyVector{11}, _, _, std::vector<ErrorCode>{EC_OK}))
        .WillOnce(Invoke([&](auto *, const auto &keys, const auto &, const auto &, const auto &) {
            CacheLocationMapVector local;
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.GetLocations(nullptr, keys, local));
            EXPECT_EQ(1, local[0].count("loc_11"));
            return std::vector<ErrorCode>{EC_TIMEOUT};
        }));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Put(nullptr, batch));
    batch.batch_properties[0]["p0"] = "new";
    EXPECT_CALL(*backup, Upsert(_, KeyVector{11}, _, _, std::vector<ErrorCode>{EC_OK}))
        .WillOnce(Invoke([&](auto *, const auto &keys, const auto &, const auto &, const auto &) {
            PropertyMapVector properties;
            EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.GetProperties(nullptr, keys, {"p0"}, properties));
            EXPECT_EQ("new", properties[0].at("p0"));
            return std::vector<ErrorCode>{EC_ERROR};
        }));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Upsert(nullptr, batch));
    EXPECT_CALL(*backup,
                DeleteLocations(_, KeyVector{11}, LocationIdsPerKey{{"loc_11"}}, std::vector<ErrorCode>{EC_OK}))
        .WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    EXPECT_CALL(*backup, Delete(_, KeyVector{11}, std::vector<ErrorCode>{EC_OK}))
        .WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    int32_t reclaimed = 0;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Delete(nullptr, {11}, {{"loc_11"}}, reclaimed));
    EXPECT_EQ(1, reclaimed);
    EXPECT_CALL(*backup, Delete(_, KeyVector{11}, std::vector<ErrorCode>{EC_NOENT}))
        .WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.Delete(nullptr, {11}));
}

TEST_F(MetaStorageBackendManagerTest, TestTrimPersistentOrphansSkipsLiveLocalKeys) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    auto batch = MakeBatch({11, 12});
    ASSERT_EQ(std::vector<ErrorCode>({EC_OK, EC_OK}),
              backup->MetaLocalBackend::Put(nullptr, batch.batch_keys, batch.batch_locations, batch.batch_properties));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              mgr.cache_backend_->Put(nullptr,
                                      KeyVector{11},
                                      CacheLocationMapVector{batch.batch_locations[0]},
                                      PropertyMapVector{batch.batch_properties[0]}));

    std::string next_cursor;
    KeyVector listed_keys;
    ASSERT_EQ(EC_OK, mgr.ListKeys(nullptr, SCAN_BASE_CURSOR, 100, next_cursor, listed_keys));
    EXPECT_EQ(KeyVector{11}, listed_keys);
    listed_keys.clear();
    ASSERT_EQ(EC_OK, mgr.ListPersistentKeys(nullptr, SCAN_BASE_CURSOR, 100, next_cursor, listed_keys));
    std::sort(listed_keys.begin(), listed_keys.end());
    EXPECT_EQ((KeyVector{11, 12}), listed_keys);

    EXPECT_CALL(*backup, ForceDelete(_, KeyVector{12}))
        .WillOnce(Invoke([backup](RequestContext *ctx, const KeyTypeVec &keys) {
            return backup->MetaLocalBackend::Delete(ctx, keys);
        }));
    KeyVector trimmed_keys;
    EXPECT_EQ(EC_OK, mgr.TrimPersistentOrphans(nullptr, {11, 12}, trimmed_keys));
    EXPECT_EQ(KeyVector{12}, trimmed_keys);

    std::vector<bool> persistent_exists;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              backup->MetaLocalBackend::Exists(nullptr, {11, 12}, persistent_exists));
    EXPECT_EQ((std::vector<bool>{true, false}), persistent_exists);
}

TEST_F(MetaStorageBackendManagerTest, TestSyncAllUsesPersistentBackend) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);

    EXPECT_CALL(*backup, SyncAll()).WillOnce(Return(false));
    EXPECT_FALSE(mgr.SyncAll());
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryDeletingForceEnqueuesFailedAdmissions) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    auto batch = MakeBatch({11, 12, 13, 14});
    auto set_status = [&batch](size_t key_index, const std::string &location_id, CacheLocationStatus status) {
        auto location = std::make_shared<CacheLocation>(*batch.batch_locations[key_index].at(location_id));
        location->set_status(status);
        batch.batch_locations[key_index][location_id] = std::move(location);
    };
    set_status(0, "loc_11", CLS_DELETING);
    set_status(1, "loc_12", CLS_DELETING);
    set_status(2, "loc_13", CLS_WRITING);
    set_status(3, "loc_14", CLS_DELETING);
    batch.batch_secondary_admission_indices = {0, 1, 3};

    EXPECT_CALL(*backup,
                Upsert(_, KeyVector({11, 12, 13, 14}), _, _, std::vector<ErrorCode>({EC_OK, EC_OK, EC_OK, EC_OK})))
        .WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT, EC_OK, EC_TIMEOUT, EC_TIMEOUT}));
    EXPECT_CALL(*backup, ForceUpsert(_, KeyVector({11, 14}), _, _))
        .WillOnce(Invoke([](auto *, const auto &, const auto &locations, const auto &properties) {
            EXPECT_EQ(2, locations.size());
            EXPECT_EQ(CLS_DELETING, locations[0].at("loc_11")->status());
            EXPECT_EQ("p0_11", properties[0].at("p0"));
            EXPECT_EQ(CLS_DELETING, locations[1].at("loc_14")->status());
            return std::vector<ErrorCode>{EC_OK, EC_TIMEOUT};
        }));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_TIMEOUT}), mgr.Upsert(nullptr, batch));

    CacheLocationMapVector local;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK}),
              mgr.GetLocationsFromPrimary(nullptr, {11, 12, 13, 14}, local));
    EXPECT_EQ(CLS_DELETING, local[0].at("loc_11")->status());
    EXPECT_EQ(CLS_DELETING, local[1].at("loc_12")->status());
    EXPECT_EQ(CLS_WRITING, local[2].at("loc_13")->status());
    EXPECT_EQ(CLS_DELETING, local[3].at("loc_14")->status());
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryDeletingForceEnqueueDisabledReturnsSecondaryError) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    mgr.force_deleting_async_enqueue_ = false;
    auto batch = MakeBatch({11});
    auto deleting_location = std::make_shared<CacheLocation>(*batch.batch_locations[0].at("loc_11"));
    deleting_location->set_status(CLS_DELETING);
    batch.batch_locations[0]["loc_11"] = std::move(deleting_location);
    batch.batch_secondary_admission_indices = {0};

    EXPECT_CALL(*backup, Upsert(_, KeyVector({11}), _, _, std::vector<ErrorCode>({EC_OK})))
        .WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    EXPECT_CALL(*backup, ForceUpsert(_, _, _, _)).Times(0);
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, mgr.Upsert(nullptr, batch));

    CacheLocationMapVector local;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.GetLocationsFromPrimary(nullptr, {11}, local));
    EXPECT_EQ(CLS_DELETING, local[0].at("loc_11")->status());
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryBacksUpOnlySuccessfulLocalItems) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr, std::make_unique<RejectSecondLocal>());
    auto batch = MakeBatch({11, 12, 13});
    EXPECT_CALL(*backup, Put(_, KeyVector({11, 12, 13}), _, _, std::vector<ErrorCode>({EC_OK, EC_NOSPC, EC_OK})))
        .WillOnce(Invoke([](auto *, const auto &, const auto &locations, const auto &properties, const auto &gate) {
            EXPECT_EQ(1, locations[0].count("loc_11"));
            EXPECT_EQ(1, locations[2].count("loc_13"));
            EXPECT_EQ("p0_13", properties[2].at("p0"));
            return gate;
        }));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC, EC_OK}), mgr.Put(nullptr, batch));
}

TEST_F(MetaStorageBackendManagerTest, OnlyBackfilledReporterIdentitiesQualifyForSnapshotRecovery) {
    MetaStorageBackendManager mgr;
    InitMemoryPrimary(mgr);
    const auto type = DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L2;
    const std::string host = "192.0.2.10:8080";
    const auto id = "kvs#event_report_l2#mem#" + host;
    auto location = std::make_shared<CacheLocation>(*MakeLocation(id, "event_report://" + host + "/mem"));
    location->set_type(type);
    const CacheLocationMapVector locations{{{id, location}}};
    int64_t skipped = 0;
    bool success = false;
    EXPECT_EQ(0, mgr.BackfillKeysToCache({1}, locations, {{}}, {EC_NOENT}, 16, 0, skipped, success));
    EXPECT_FALSE(mgr.RecoveredReporter(type, host));
    EXPECT_EQ(1, mgr.BackfillKeysToCache({1}, locations, {{}}, {EC_OK}, 16, 0, skipped, success));
    ASSERT_TRUE(success);
    EXPECT_TRUE(mgr.RecoveredReporter(type, host));
    EXPECT_FALSE(mgr.RecoveredReporter(type, "192.0.2.11:8080"));
    EXPECT_FALSE(mgr.RecoveredReporter(DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5, host));
}

TEST_F(MetaStorageBackendManagerTest, RecoveryGrowthUsesOnlyMatchingLocalLocationsWithoutTouchingThem) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    const auto previous = std::make_shared<CacheLocation>(*MakeLocation("target", "short"));
    previous->set_cache_key_meta(std::string(2048, 'm'));
    const CacheLocationMap initial{{"target", previous}};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backup->MetaLocalBackend::Put(nullptr, {7}, {initial}, {{}}));

    size_t growth = 0;
    ASSERT_TRUE(mgr.EstimateRecoveryGrowth(nullptr, {7}, {initial}, growth));
    EXPECT_GT(growth, previous->EstimateMemUsage());
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->Put(nullptr, {7}, {initial}, {{}}));
    const auto oldest = mgr.cache_backend_->GetOldestAccessTime();
    const auto usage = mgr.cache_backend_->GetMemUsage();

    const auto incoming = MakeLocation("target", std::string(512, 'x'));
    CacheLocation replacement(*incoming);
    replacement.set_cache_key_meta(previous->cache_key_meta());
    ASSERT_TRUE(mgr.EstimateRecoveryGrowth(nullptr, {7}, {{{"target", incoming}}}, growth));
    EXPECT_GT(growth, 0u);
    EXPECT_EQ(replacement.EstimateMemUsage() - previous->EstimateMemUsage(), growth);
    const CacheLocationMap other{{"other", MakeLocation("other", "uri")}};
    ASSERT_TRUE(mgr.EstimateRecoveryGrowth(nullptr, {7}, {other}, growth));
    EXPECT_GT(growth, 0u);
    auto both = other;
    both.emplace("target", incoming);
    ASSERT_TRUE(mgr.EstimateRecoveryGrowth(nullptr, {7}, {both}, growth));
    EXPECT_EQ(oldest, mgr.cache_backend_->GetOldestAccessTime());
    EXPECT_EQ(usage, mgr.cache_backend_->GetMemUsage());
}

TEST_F(MetaStorageBackendManagerTest, RecoveryGrowthBatchesColdReadsWithoutFillingTheCache) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
    auto *backup = persistent.get();
    ASSERT_NO_FATAL_FAILURE(InitRecoveringPair(mgr, std::move(persistent), true));

    // 1 is hot, 2 has a cold sibling and properties, 3 is new, 4 has a pending delete.
    auto seed = MakeBatch({1, 2, 4});
    seed.batch_locations[1]["sibling"] = MakeLocation("sibling", std::string(4096, 's'));
    seed.batch_properties[1]["p0"] = std::string(8192, 'p');
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              backup->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    auto &cache = *mgr.cache_backend_;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, cache.Put(nullptr, {1}, {seed.batch_locations[0]}, {{}}));
    mgr.deleted_keys_.insert(4);
    const auto usage = cache.GetMemUsage();
    const auto oldest = cache.GetOldestAccessTime();

    auto patch = MakeBatch({1, 2, 3, 4});
    patch.batch_properties.clear();
    patch.batch_locations[0]["loc_1"] = MakeLocation("loc_1", std::string(1024, 'h'));
    size_t growth = 0;
    ASSERT_TRUE(mgr.EstimateRecoveryGrowth(nullptr, patch.batch_keys, patch.batch_locations, growth));
    EXPECT_EQ((std::vector<KeyTypeVec>{{2, 3}}), backup->full_get_keys);
    EXPECT_EQ(usage, cache.GetMemUsage());
    EXPECT_EQ(oldest, cache.GetOldestAccessTime());
    EXPECT_TRUE(backup->writes.empty());

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK}), mgr.Upsert(nullptr, patch));
    EXPECT_GT(cache.GetMemUsage(), usage);
    EXPECT_LE(cache.GetMemUsage() - usage, growth);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), cache.Get(nullptr, {2, 4}, locations, properties));
    EXPECT_EQ(1u, locations[0].count("sibling"));
    EXPECT_EQ(seed.batch_properties[1].at("p0"), properties[0].at("p0"));
    EXPECT_EQ(0u, properties[1].count("p0"));
}

TEST_F(MetaStorageBackendManagerTest, RecoveryGrowthCoversColdFillPeakAndRejectsReadFailures) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<PartialFillFailureBackend>();
    auto *backup = persistent.get();
    ASSERT_NO_FATAL_FAILURE(InitRecoveringPair(mgr, std::move(persistent), true));
    const CacheLocationMap old{{"target", MakeLocation("target", std::string(16384, 'x'))}};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backup->Put(nullptr, {7}, {old}, {{}}));
    const CacheLocationMap incoming{{"target", MakeLocation("target", "short")}};

    size_t growth = 0;
    backup->failed_key = 7;
    EXPECT_FALSE(mgr.EstimateRecoveryGrowth(nullptr, {7}, {incoming}, growth));
    backup->failed_key = 0;
    ASSERT_TRUE(mgr.EstimateRecoveryGrowth(nullptr, {7}, {incoming}, growth));
    EXPECT_EQ(0u, mgr.cache_backend_->GetMemUsage());

    // Upsert must install the entire old value before it can replace the target.
    ASSERT_TRUE(mgr.EnsureKeyInCache(nullptr, {7}));
    const size_t peak = mgr.cache_backend_->GetMemUsage();
    EXPECT_LE(peak, growth);
    auto patch = MakeBatch({7});
    patch.batch_locations = {incoming};
    patch.batch_properties.clear();
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Upsert(nullptr, patch));
    EXPECT_LT(mgr.cache_backend_->GetMemUsage(), peak);
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryMaintenanceUsesLocalAndDoesNotTouchAccessTime) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    auto batch = MakeBatch({11});
    batch.batch_locations[0]["sibling"] = MakeLocation("sibling", "uri_sibling");
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Put(nullptr, batch));
    const auto oldest = mgr.GetOldestAccessTime();
    CacheLocationMapVector maps;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.GetLocationsFromPrimary(nullptr, {11}, maps));
    EXPECT_EQ(2, maps[0].size()); // empty Redis must not replace local
    LocationsPerKey locations;
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_OK}}),
              mgr.GetLocationsForMaintenance(nullptr, {11}, {{"loc_11"}}, locations));
    EXPECT_CALL(*backup, Sync(_)).Times(0);
    EXPECT_TRUE(mgr.SyncBeforeMaintenanceRead({11}));
    EXPECT_CALL(
        *backup,
        DeleteLocationsForMaintenance(_, KeyVector{11}, LocationIdsPerKey{{"loc_11"}}, std::vector<ErrorCode>{EC_OK}))
        .WillOnce(Return(std::vector<ErrorCode>{EC_ERROR}));
    int32_t reclaimed = 0;
    EXPECT_EQ(
        std::vector<ErrorCode>{EC_OK},
        mgr.DeleteLocationsForMaintenance(nullptr, {11}, {{"loc_11"}}, reclaimed, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(0, reclaimed);
    EXPECT_EQ(oldest, mgr.GetOldestAccessTime());
    EXPECT_CALL(*backup, Delete(_, KeyVector{11}, std::vector<ErrorCode>{EC_OK}))
        .WillOnce(Return(std::vector<ErrorCode>{EC_ERROR}));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK},
              mgr.DeleteLocationsForMaintenance(
                  nullptr, {11}, {{"sibling"}}, reclaimed, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(1, reclaimed);
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryOpenRetainsAsyncRecovery) {
    for (int failures : {0, 10}) {
        MetaStorageBackendManager mgr;
        auto *backup = InitMemoryPrimary(mgr);
        (void)backup;
        mgr.opened_ = false;
        auto scripted = std::make_unique<ScriptedRecoverPersistentBackend>(failures, 0, false);
        auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        ASSERT_EQ(EC_OK, scripted->Init("test", config));
        mgr.persistent_backend_ = std::move(scripted);
        EXPECT_EQ(EC_OK, mgr.Open());
        ASSERT_NE(nullptr, mgr.recoverer_);
        mgr.recoverer_->Wait();
        EXPECT_EQ(failures == 0, mgr.GetRecoverState() == MetaStorageBackendManager::RecoverState::kRunning);
    }
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryRecoverUsesPersistentFirstAndKeepsBaseFallback) {
    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "1");
    MetaStorageBackendManager mgr;
    // Destruction also releases the waiter if an assertion exits early.
    std::promise<void> resume;
    InitMemoryPrimary(mgr);
    auto persistent = std::make_unique<PausedRecoverBackend>(resume.get_future().share(), 1);
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    ASSERT_EQ(EC_OK, persistent->Init("test", config));
    ASSERT_EQ(EC_OK, persistent->Open());
    auto seed = MakeBatch({11, 12});
    seed.batch_locations[1]["sibling"] = MakeLocation("sibling", "sibling_uri");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              persistent->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    auto ready = persistent->snapshot_ready.get_future();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.opened_ = false;
    ASSERT_EQ(EC_OK, mgr.Open());
    ASSERT_EQ(std::future_status::ready, ready.wait_for(std::chrono::seconds(2)));
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
    CacheLocationMapVector maps;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.GetLocations(nullptr, {11}, maps)); // Redis fallback
    EXPECT_EQ(1, maps[0].count("loc_11"));
    auto added = MakeBatch({13});
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Put(nullptr, added));
    // Recover keeps the original persistent-first write and cache-fallback
    // behavior. The existing tombstone still blocks the paused stale backfill.
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.Delete(nullptr, {11}));
    EXPECT_EQ(1, mgr.deleted_keys_.count(11));
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.GetLocations(nullptr, {11}, maps));
    PropertyMapVector properties;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.Get(nullptr, {11}, maps, properties));
    LocationsPerKey location_values;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.GetLocationValues(nullptr, {11}, location_values));
    LocationIdsPerKey location_ids;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.GetLocationIds(nullptr, {11}, location_ids));
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.GetProperties(nullptr, {11}, {"p0"}, properties));
    std::vector<bool> exists;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Exists(nullptr, {11}, exists));
    EXPECT_EQ(std::vector<bool>{false}, exists);
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}}),
              mgr.GetLocations(nullptr, {11}, {{"loc_11"}}, location_values));
    std::vector<ErrorCode> key_results;
    EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}}),
              mgr.GetLocationsWithKeyStatus(nullptr, {11}, {{"loc_11"}}, location_values, key_results));
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, key_results);
    auto update = MakeBatch({12});
    update.batch_properties[0]["new_property"] = "new_value";
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Upsert(nullptr, update));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->GetLocations(nullptr, {12}, maps));
    EXPECT_EQ(2, maps[0].size()); // partial upsert retained the recovered sibling
    int32_t reclaimed = 0;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Delete(nullptr, {12}, {{"loc_12"}}, reclaimed));
    EXPECT_EQ(0, reclaimed);
    resume.set_value();
    mgr.recoverer_->Wait();
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
    EXPECT_TRUE(mgr.deleted_keys_.empty());
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK, EC_OK}), mgr.GetLocations(nullptr, {11, 12, 13}, maps));
    EXPECT_EQ(1, maps[1].size());
    EXPECT_EQ(1, maps[1].count("sibling"));
    EXPECT_EQ(1, maps[2].count("loc_13"));
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryRecoveryWritePolicyDoesNotChangeMidOperation) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    auto batch = MakeBatch({11});
    EXPECT_CALL(*backup, Put(_, KeyVector{11}, _, _))
        .WillOnce(Invoke([&](auto *, const auto &keys, const auto &, const auto &) {
            CacheLocationMapVector local;
            EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.cache_backend_->GetLocations(nullptr, keys, local));
            mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
            return std::vector<ErrorCode>{EC_OK};
        }));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Put(nullptr, batch));
    CacheLocationMapVector maps;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.GetLocations(nullptr, {11}, maps));
    EXPECT_EQ(1, maps[0].count("loc_11"));
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryRecoverRejectsWritesWhenPersistentFails) {
    MetaStorageBackendManager mgr;
    auto *backup = InitMemoryPrimary(mgr);
    auto batch = MakeBatch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              mgr.cache_backend_->Put(nullptr, batch.batch_keys, batch.batch_locations, batch.batch_properties));
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    EXPECT_CALL(*backup, Put(_, _, _, _)).WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    auto added = MakeBatch({12});
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, mgr.Put(nullptr, added));
    EXPECT_CALL(*backup, Upsert(_, _, _, _)).WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    batch.batch_properties[0]["p0"] = "must_not_commit";
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, mgr.Upsert(nullptr, batch));
    EXPECT_CALL(*backup, Delete(_, _)).WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, mgr.Delete(nullptr, {11}));
    EXPECT_CALL(*backup, DeleteLocations(_, _, _)).WillOnce(Return(std::vector<ErrorCode>{EC_TIMEOUT}));
    int32_t reclaimed = 0;
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, mgr.Delete(nullptr, {11}, {{"loc_11"}}, reclaimed));
    EXPECT_EQ(0, reclaimed);
    EXPECT_EQ(0, mgr.deleted_keys_.count(11));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}), mgr.Get(nullptr, {11, 12}, locations, properties));
    EXPECT_EQ("p0_11", properties[0].at("p0"));
}

// --- Init / lifecycle ---------------------------------------------------------

TEST_F(MetaStorageBackendManagerTest, TestInitBadArgs) {
    MetaStorageBackendManager mgr;
    // empty instance_id and null config both rejected.
    ASSERT_EQ(EC_BADARGS, mgr.Init(/*instance_id*/ "", std::make_shared<MetaStorageBackendConfig>()));
    ASSERT_EQ(EC_BADARGS, mgr.Init(/*instance_id*/ "inst", nullptr));
}

TEST_F(MetaStorageBackendManagerTest, TestInitSingleBackend) {
    // No persistent_type/cache_type params in URI -> single-backend mode
    // (cache_backend_ stays null, recover_state goes straight to kRunning).
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_single";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_single", MakeSingleConfig(path)));
    ASSERT_TRUE(mgr.persistent_backend_);
    ASSERT_FALSE(mgr.cache_backend_);
    ASSERT_EQ(EC_OK, mgr.Open());
    ASSERT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestInitDualBackend) {
    // URI params present -> dual-backend mode (persistent=dummy + local cache).
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_dual_init";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_dual", MakeDualConfig(path)));
    ASSERT_TRUE(mgr.persistent_backend_);
    ASSERT_TRUE(mgr.cache_backend_);
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);
    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, IdleReclaimSkipsRecoveryThenChecksOnlyTheRunningCache) {
    MetaStorageBackendManager mgr;
    auto backing = std::make_unique<ScriptedRecoverPersistentBackend>(0, 0, false);
    auto *persistent = backing.get();
    InitRecoveringPair(mgr, std::move(backing), true);
    IdleReclaimScan scan;
    bool has_keys = false;
    bool complete = false;
    EXPECT_NE(EC_OK, mgr.ProbeIdleReclaimKeys(nullptr, scan, has_keys, complete));
    EXPECT_FALSE(complete);

    mgr.OnRecoverComplete();
    ASSERT_EQ(EC_OK, mgr.ProbeIdleReclaimKeys(nullptr, scan, has_keys, complete));
    EXPECT_FALSE(has_keys);
    EXPECT_TRUE(complete);
    auto batch = MakeBatch({42});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              mgr.cache_backend_->Put(
                  request_context_.get(), batch.batch_keys, batch.batch_locations, batch.batch_properties));
    scan = {};
    ASSERT_EQ(EC_OK, mgr.ProbeIdleReclaimKeys(nullptr, scan, has_keys, complete));
    EXPECT_TRUE(has_keys);
    EXPECT_EQ(0, persistent->list_calls());
}

TEST_F(MetaStorageBackendManagerTest, IdleReclaimScansAllShardsAndStopsOnAHitOrError) {
    struct Shards : MetaRedisBackend {
        ErrorCode GetScanShardCount(int32_t &count) noexcept override {
            count = 2;
            return EC_OK;
        }
        ErrorCode ListKeysInShard(RequestContext *,
                                  int32_t shard,
                                  const std::string &cursor,
                                  int64_t,
                                  std::string &next,
                                  KeyTypeVec &keys) noexcept override {
            if (shard == 0) {
                next = cursor == "0" ? "42" : "0";
                return EC_OK;
            }
            EXPECT_EQ(1, shard);
            EXPECT_EQ("0", cursor);
            next = "0";
            if (hit) {
                keys.push_back(123);
            }
            return result;
        }
        bool hit = false;
        ErrorCode result = EC_OK;
    };
    MetaStorageBackendManager mgr;
    auto backend = std::make_unique<Shards>();
    auto *shards = backend.get();
    mgr.persistent_backend_ = std::move(backend);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    const auto probe = [&](ErrorCode result, bool hit) {
        shards->hit = hit;
        shards->result = result;
        IdleReclaimScan scan;
        bool has_keys = false;
        bool complete = false;
        for (int page = 0; page < 2; ++page) {
            ASSERT_EQ(EC_OK, mgr.ProbeIdleReclaimKeys(nullptr, scan, has_keys, complete));
            EXPECT_FALSE(has_keys);
            EXPECT_FALSE(complete);
        }
        EXPECT_EQ(result, mgr.ProbeIdleReclaimKeys(nullptr, scan, has_keys, complete));
        EXPECT_EQ(hit, has_keys);
        EXPECT_EQ(result == EC_OK && !hit, complete);
    };
    probe(EC_OK, false);
    probe(EC_OK, true);
    probe(EC_TIMEOUT, false);
}

TEST_F(MetaStorageBackendManagerTest, TestSingleTaskReclaimSamplingTracksActualSourceAndRecovery) {
    MetaStorageBackendManager mgr;
    EXPECT_FALSE(mgr.PreferSingleTaskReclaimSampling());
    mgr.persistent_backend_ = std::make_unique<MetaRedisBackend>();
    EXPECT_FALSE(mgr.PreferSingleTaskReclaimSampling());
    mgr.cache_backend_ = std::make_unique<MetaLocalBackend>();
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    EXPECT_FALSE(mgr.PreferSingleTaskReclaimSampling());
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    EXPECT_TRUE(mgr.PreferSingleTaskReclaimSampling());
    class NonLocalCache : public MetaLocalBackend {
        std::string GetStorageType() noexcept override { return "non_local_test_cache"; }
    };
    mgr.cache_backend_ = std::make_unique<NonLocalCache>();
    EXPECT_FALSE(mgr.PreferSingleTaskReclaimSampling());
    mgr.cache_backend_.reset();
    mgr.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    EXPECT_TRUE(mgr.PreferSingleTaskReclaimSampling());
}

TEST_F(MetaStorageBackendManagerTest, ReclaimScopeDeterminesSamplingSourceDuringBackfill) {
    MetaStorageBackendManager mgr;
    mgr.persistent_backend_ = std::make_unique<RecordingReclaimBackend>(11);
    mgr.cache_backend_ = std::make_unique<RecordingReclaimBackend>(22);
    MetaCacheSizing sizing{1, 0};
    sizing.enable_index_watermarks = true;
    auto group = std::make_shared<GroupCacheBudget>(sizing);
    mgr.cache_budget_ = std::make_shared<MetaCacheBudget>(group);
    auto cache = NewLRUCache(kCacheMiB, 0);
    ASSERT_EQ(EC_OK, cache->Insert("held", nullptr, &kNoopCacheItemHelper, 700000));
    mgr.cache_budget_->Bind(cache);
    group->Refresh();
    ASSERT_TRUE(group->ShouldReclaim());
    ASSERT_FALSE(group->WriteStopped());
    EXPECT_FALSE(mgr.PreferSingleTaskReclaimSampling());
    EXPECT_TRUE(mgr.PreferSingleTaskReclaimSampling(/*index_only=*/true));
    ReclaimCandidateVector candidates;
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates));
    ASSERT_EQ(1u, candidates.size());
    EXPECT_EQ(11, candidates.front().key);
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates, true, /*index_only=*/true));
    ASSERT_EQ(1u, candidates.size());
    EXPECT_EQ(22, candidates.front().key);
    ASSERT_TRUE(mgr.SupportsParallelReclaimSampling(/*index_only=*/true));
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates, true, /*index_only=*/true, {1, 2}));
    ASSERT_EQ(1u, candidates.size());
    EXPECT_EQ(22, candidates.front().key);
    const auto &local = static_cast<RecordingReclaimBackend &>(*mgr.cache_backend_);
    EXPECT_EQ(1u, local.last_partition.index);
    EXPECT_EQ(2u, local.last_partition.count);
    EXPECT_TRUE(local.read_modes.back());
    cache->Erase("held");
    group->Refresh();
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates));
    ASSERT_EQ(1u, candidates.size());
    EXPECT_EQ(11, candidates.front().key);
}

TEST_F(MetaStorageBackendManagerTest, TestSampleReclaimCandidatesUsesHotCacheTimeDuringRecovery) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<RecordingReclaimBackend>(11);
    auto cache = std::make_unique<RecordingReclaimBackend>(22, 999);
    auto *persistent_ptr = persistent.get();
    auto *cache_ptr = cache.get();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::move(cache);

    ReclaimCandidateVector candidates;
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover, std::memory_order_release);
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates));
    ASSERT_EQ(1, candidates.size());
    EXPECT_EQ(11, candidates.front().key);
    EXPECT_EQ(999, candidates.front().last_access_time_us);
    EXPECT_EQ(1, persistent_ptr->calls());
    EXPECT_EQ(0, cache_ptr->calls());
    EXPECT_EQ(1, cache_ptr->timestamp_lookup_calls());

    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning, std::memory_order_release);
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates));
    ASSERT_EQ(1, candidates.size());
    EXPECT_EQ(22, candidates.front().key);
    EXPECT_EQ(220, candidates.front().last_access_time_us);
    EXPECT_EQ(1, persistent_ptr->calls());
    EXPECT_EQ(1, cache_ptr->calls());
    EXPECT_EQ(1, cache_ptr->timestamp_lookup_calls());

    ASSERT_EQ(EC_OK, mgr.SamplePersistentReclaimCandidates(nullptr, 1, candidates));
    ASSERT_EQ(1, candidates.size());
    EXPECT_EQ(11, candidates.front().key);
    EXPECT_EQ(999, candidates.front().last_access_time_us);
    EXPECT_EQ(2, persistent_ptr->calls());
    EXPECT_EQ(1, cache_ptr->calls());
    EXPECT_EQ(2, cache_ptr->timestamp_lookup_calls());
}

TEST_F(MetaStorageBackendManagerTest, TestGroupLruStrictReadModeReachesSelectedBackend) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<RecordingReclaimBackend>(11);
    auto cache = std::make_unique<RecordingReclaimBackend>(22, 999);
    auto *persistent_ptr = persistent.get();
    auto *cache_ptr = cache.get();
    mgr.persistent_backend_ = std::move(persistent);
    ReclaimCandidateVector candidates;
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates, true));
    mgr.cache_backend_ = std::move(cache);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates, true));
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates, true));
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates));
    EXPECT_EQ((std::vector<bool>{true, true}), persistent_ptr->read_modes);
    EXPECT_EQ((std::vector<bool>{true, false}), cache_ptr->read_modes);
}

TEST_F(MetaStorageBackendManagerTest, TestGroupLruRecoveryRetainsRedisCandidatesWithoutLru) {
    for (const auto lookup_result : {EC_OK, EC_NOENT}) {
        SCOPED_TRACE(static_cast<int>(lookup_result));
        MetaStorageBackendManager mgr;
        auto persistent = std::make_unique<ScriptedReclaimReadBackend<MetaRedisBackend>>();
        persistent->errors = {EC_NOENT, EC_NOENT};
        persistent->properties = {{}, {}};
        auto cache = std::make_unique<RecordingReclaimBackend>(22, 999, lookup_result);
        auto *cache_ptr = cache.get();
        mgr.persistent_backend_ = std::move(persistent);
        mgr.cache_backend_ = std::move(cache);
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);

        ReclaimCandidateVector candidates;
        ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 2, candidates, true));
        ASSERT_EQ(2, candidates.size());
        EXPECT_EQ(1, candidates[0].key);
        EXPECT_EQ(2, candidates[1].key);
        for (const auto &candidate : candidates) {
            EXPECT_EQ(lookup_result == EC_OK ? 999 : 0, candidate.last_access_time_us);
        }
        EXPECT_EQ(1, cache_ptr->timestamp_lookup_calls());
    }
}

TEST_F(MetaStorageBackendManagerTest, TestSampleReclaimCandidatesFallsBackForRecoveryCacheMiss) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<RecordingReclaimBackend>(11);
    auto cache = std::make_unique<RecordingReclaimBackend>(22, 0, EC_NOENT);
    auto *cache_ptr = cache.get();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::move(cache);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover, std::memory_order_release);

    ReclaimCandidateVector candidates;
    ASSERT_EQ(EC_OK, mgr.SampleReclaimCandidates(nullptr, 1, candidates));
    ASSERT_EQ(1, candidates.size());
    EXPECT_EQ(11, candidates.front().key);
    EXPECT_EQ(110, candidates.front().last_access_time_us);
    EXPECT_EQ(1, cache_ptr->timestamp_lookup_calls());
}

TEST_F(MetaStorageBackendManagerTest, TestSampleReclaimCandidatesStopsOnRecoveryCacheReadFailure) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<RecordingReclaimBackend>(11);
    auto cache = std::make_unique<RecordingReclaimBackend>(22, 0, EC_ERROR);
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::move(cache);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover, std::memory_order_release);

    ReclaimCandidateVector candidates;
    EXPECT_EQ(EC_ERROR, mgr.SampleReclaimCandidates(nullptr, 1, candidates));
    EXPECT_TRUE(candidates.empty());
}

TEST_F(MetaStorageBackendManagerTest, TestInitIsTransactionalAndOneShot) {
    auto invalid_cache_config = std::make_shared<MetaStorageBackendConfig>();
    invalid_cache_config->SetStorageType(META_CACHED_BACKEND_TYPE_STR);
    invalid_cache_config->SetStorageUri(
        "file:///tmp/kvcm_invalid_cache?persistent_type=dummy&cache_type=unknown_backend");

    MetaStorageBackendManager mgr;
    EXPECT_EQ(EC_ERROR, mgr.Init("failed_dual", invalid_cache_config));
    EXPECT_FALSE(mgr.persistent_backend_);
    EXPECT_FALSE(mgr.cache_backend_);
    EXPECT_TRUE(mgr.instance_id_.empty());

    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_transactional_retry";
    std::filesystem::remove(path);
    ASSERT_EQ(EC_OK, mgr.Init("valid_after_failure", MakeSingleConfig(path)));
    auto *const persistent_backend = mgr.persistent_backend_.get();
    ASSERT_NE(nullptr, persistent_backend);

    EXPECT_EQ(EC_ERROR, mgr.Init("must_not_replace", MakeDualConfig(path + "_other")));
    EXPECT_EQ("valid_after_failure", mgr.instance_id_);
    EXPECT_EQ(persistent_backend, mgr.persistent_backend_.get());
    EXPECT_FALSE(mgr.cache_backend_);
}

TEST_F(MetaStorageBackendManagerTest, TestCacheOpenFailureRollsBackBothBackends) {
    auto persistent_calls = std::make_shared<BackendLifecycleCalls>();
    auto cache_calls = std::make_shared<BackendLifecycleCalls>();
    cache_calls->open_result = EC_ERROR;

    MetaStorageBackendManager mgr;
    mgr.instance_id_ = "rollback_instance";
    mgr.persistent_backend_ = std::make_unique<LifecycleMetaLocalBackend>(persistent_calls);
    mgr.cache_backend_ = std::make_unique<LifecycleMetaLocalBackend>(cache_calls);

    EXPECT_EQ(EC_ERROR, mgr.Open());
    EXPECT_FALSE(mgr.opened_);
    EXPECT_EQ(1, persistent_calls->open_calls);
    EXPECT_EQ(1, cache_calls->open_calls);
    EXPECT_EQ(1, persistent_calls->close_calls);
    EXPECT_EQ(1, cache_calls->close_calls);
    EXPECT_FALSE(mgr.recoverer_);
}

TEST_F(MetaStorageBackendManagerTest, TestPersistentOpenFailureRollsBackBackend) {
    auto persistent_calls = std::make_shared<BackendLifecycleCalls>();
    persistent_calls->open_result = EC_ERROR;

    MetaStorageBackendManager mgr;
    mgr.instance_id_ = "persistent_rollback_instance";
    mgr.persistent_backend_ = std::make_unique<LifecycleMetaLocalBackend>(persistent_calls);

    EXPECT_EQ(EC_ERROR, mgr.Open());
    EXPECT_FALSE(mgr.recoverer_);
    EXPECT_FALSE(mgr.opened_);
    EXPECT_EQ(1, persistent_calls->open_calls);
    EXPECT_EQ(1, persistent_calls->close_calls);
}

TEST_F(MetaStorageBackendManagerTest, TestRepeatedOpenIsRejectedWithoutReopeningBackend) {
    auto persistent_calls = std::make_shared<BackendLifecycleCalls>();

    MetaStorageBackendManager mgr;
    mgr.instance_id_ = "repeat_open_instance";
    mgr.persistent_backend_ = std::make_unique<LifecycleMetaLocalBackend>(persistent_calls);

    ASSERT_EQ(EC_OK, mgr.Open());
    EXPECT_TRUE(mgr.opened_);
    EXPECT_EQ(EC_ERROR, mgr.Open());
    EXPECT_EQ(1, persistent_calls->open_calls);

    EXPECT_EQ(EC_OK, mgr.Close());
    EXPECT_FALSE(mgr.opened_);
    EXPECT_EQ(1, persistent_calls->close_calls);
}

TEST_F(MetaStorageBackendManagerTest, TestCloseIsIdempotent) {
    auto persistent_calls = std::make_shared<BackendLifecycleCalls>();

    MetaStorageBackendManager mgr;
    mgr.instance_id_ = "repeat_close_instance";
    mgr.persistent_backend_ = std::make_unique<LifecycleMetaLocalBackend>(persistent_calls);

    ASSERT_EQ(EC_OK, mgr.Open());
    ASSERT_EQ(EC_OK, mgr.Close());
    EXPECT_EQ(EC_OK, mgr.Close());
    EXPECT_EQ(1, persistent_calls->close_calls);
}

TEST_F(MetaStorageBackendManagerTest, TestDestructorClosesOpenedBackendExactlyOnce) {
    auto persistent_calls = std::make_shared<BackendLifecycleCalls>();

    {
        MetaStorageBackendManager mgr;
        mgr.instance_id_ = "destructor_close_instance";
        mgr.persistent_backend_ = std::make_unique<LifecycleMetaLocalBackend>(persistent_calls);

        ASSERT_EQ(EC_OK, mgr.Open());
        EXPECT_EQ(0, persistent_calls->close_calls);
    }

    EXPECT_EQ(1, persistent_calls->close_calls);
}

TEST_F(MetaStorageBackendManagerTest, TestConcurrentLocationValueReadsAreLocalOnly) {
    MetaStorageBackendManager mgr;
    EXPECT_FALSE(mgr.SupportsConcurrentLocationValueReads());
    EXPECT_FALSE(mgr.SupportsSingleLocationRmw());

    mgr.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    EXPECT_TRUE(mgr.SupportsConcurrentLocationValueReads());
    EXPECT_TRUE(mgr.SupportsSingleLocationRmw());

    mgr.cache_backend_ = std::make_unique<MetaLocalBackend>();
    EXPECT_FALSE(mgr.SupportsConcurrentLocationValueReads());
    EXPECT_FALSE(mgr.SupportsSingleLocationRmw());

    mgr.cache_backend_.reset();
    mgr.persistent_backend_ = std::make_unique<MalformedMetaCacheBackend>();
    EXPECT_TRUE(mgr.SupportsConcurrentLocationValueReads());
    EXPECT_FALSE(mgr.SupportsSingleLocationRmw());

    mgr.persistent_backend_ = std::make_unique<MetaDummyBackend>();
    EXPECT_FALSE(mgr.SupportsConcurrentLocationValueReads());
    EXPECT_FALSE(mgr.SupportsSingleLocationRmw());
}

TEST_F(MetaStorageBackendManagerTest, TestPureLocalHashSeedIsNotExposedForCachedOrNonLocalBackends) {
    MetaStorageBackendManager mgr;
    uint32_t hash_seed = 0;
    EXPECT_FALSE(mgr.GetPureLocalCacheHashSeed(hash_seed));

    auto backend_config = std::make_shared<MetaStorageBackendConfig>();
    auto local_backend = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, local_backend->Init("hash_seed_local", backend_config));
    uint32_t expected_hash_seed = 0;
    ASSERT_TRUE(local_backend->GetCacheHashSeed(expected_hash_seed));
    mgr.persistent_backend_ = std::move(local_backend);
    ASSERT_TRUE(mgr.GetPureLocalCacheHashSeed(hash_seed));
    EXPECT_EQ(expected_hash_seed, hash_seed);

    mgr.cache_backend_ = std::make_unique<MetaLocalBackend>();
    EXPECT_FALSE(mgr.GetPureLocalCacheHashSeed(hash_seed));

    mgr.cache_backend_.reset();
    mgr.persistent_backend_ = std::make_unique<MetaDummyBackend>();
    EXPECT_FALSE(mgr.GetPureLocalCacheHashSeed(hash_seed));
}

TEST_F(MetaStorageBackendManagerTest, RunningCacheUsesCompactReads) {
    MetaStorageBackendManager mgr;
    const auto config = MakeDualConfig(GetPrivateTestRuntimeDataPath() + "compact");
    ASSERT_EQ(EC_OK, mgr.Init("compact", config, std::make_unique<MalformedMetaCacheBackend>()));
    ASSERT_EQ(EC_OK, mgr.Open());
    ASSERT_NO_FATAL_FAILURE(WaitRunning(mgr));

    const KeyVector keys{1};
    auto batch = MakeBatch(keys);
    // The cache's legacy read returns malformed rows. Only its compact read returns the admitted key.
    ASSERT_THAT(mgr.cache_backend_->PutIfAbsent(nullptr, keys, batch.batch_locations, batch.batch_properties),
                ElementsAre(EC_OK));
    CompactLocationsPerKey cached;
    EXPECT_THAT(mgr.GetLocationValuesCompact(nullptr, keys.data(), keys.size(), cached), ElementsAre(EC_OK));
    EXPECT_THAT(cached.offsets, ElementsAre(0, 1));
    EXPECT_THAT(cached.values, ElementsAre(batch.batch_locations[0].at("loc_1")));
}

TEST_F(MetaStorageBackendManagerTest, TestMalformedCacheReadShapesFailClosed) {
    MetaStorageBackendManager mgr;
    mgr.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    mgr.cache_backend_ = std::make_unique<MalformedMetaCacheBackend>();
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);

    const KeyVector keys{1, 2};
    CacheLocationMapVector all_locations;
    PropertyMapVector all_properties;
    const auto get_results = mgr.Get(request_context_.get(), keys, all_locations, all_properties);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), get_results);
    EXPECT_EQ(2u, all_locations.size());
    EXPECT_EQ(2u, all_properties.size());

    const auto all_location_results = mgr.GetLocations(request_context_.get(), keys, all_locations);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), all_location_results);
    EXPECT_EQ(2u, all_locations.size());

    const LocationIdsPerKey requested_ids{{"a"}, {"b", "c"}};
    LocationsPerKey locations;
    const auto per_location = mgr.GetLocations(request_context_.get(), keys, requested_ids, locations);
    ASSERT_EQ(2u, per_location.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR}), per_location[0]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), per_location[1]);
    ASSERT_EQ(2u, locations.size());
    EXPECT_EQ(1u, locations[0].size());
    EXPECT_EQ(2u, locations[1].size());

    std::vector<ErrorCode> key_error_codes;
    const auto with_key_status =
        mgr.GetLocationsWithKeyStatus(request_context_.get(), keys, requested_ids, locations, key_error_codes);
    ASSERT_EQ(2u, with_key_status.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR}), with_key_status[0]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), with_key_status[1]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), key_error_codes);
    ASSERT_EQ(2u, locations.size());
    EXPECT_EQ(1u, locations[0].size());
    EXPECT_EQ(2u, locations[1].size());

    LocationIdsPerKey location_ids;
    const auto per_key = mgr.GetLocationIds(request_context_.get(), keys, location_ids);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), per_key);
    EXPECT_EQ(2u, location_ids.size());

    LocationsPerKey location_values;
    const auto value_results = mgr.GetLocationValues(request_context_.get(), keys, location_values);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), value_results);
    EXPECT_EQ(2u, location_values.size());

    const auto property_results = mgr.GetProperties(request_context_.get(), keys, {"field"}, all_properties);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), property_results);
    EXPECT_EQ(2u, all_properties.size());

    std::vector<bool> exists;
    const auto exists_results = mgr.Exists(request_context_.get(), keys, exists);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), exists_results);
    EXPECT_EQ((std::vector<bool>{false, false}), exists);
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverFillMalformedShapesFailClosed) {
    const KeyVector keys{1, 2};

    MetaStorageBackendManager malformed_exists;
    malformed_exists.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    malformed_exists.cache_backend_ = std::make_unique<MalformedMetaCacheBackend>();
    malformed_exists.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    BatchMetaData upsert = MakeBatch(keys);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), malformed_exists.Upsert(request_context_.get(), upsert));

    MetaStorageBackendManager malformed_get;
    malformed_get.persistent_backend_ = std::make_unique<MalformedPersistentGetBackend>();
    malformed_get.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
    EXPECT_FALSE(malformed_get.EnsureKeyInCache(request_context_.get(), keys));

    MetaStorageBackendManager malformed_put;
    malformed_put.cache_backend_ = std::make_unique<RecoverContractCacheBackend>(std::vector<ErrorCode>{EC_OK});
    const CacheLocationMapVector locations(keys.size());
    const PropertyMapVector properties(keys.size());
    bool backfill_success = true;
    int64_t skipped_dirty_keys = 0;
    EXPECT_EQ(0,
              malformed_put.BackfillKeysToCache(
                  keys, locations, properties, {EC_OK, EC_OK}, 256, 33, skipped_dirty_keys, backfill_success));
    EXPECT_FALSE(backfill_success);
    backfill_success = true;
    EXPECT_EQ(0,
              malformed_put.BackfillKeysToCache(keys,
                                                CacheLocationMapVector(1),
                                                properties,
                                                std::vector<ErrorCode>{EC_OK, EC_OK},
                                                256,
                                                33,
                                                skipped_dirty_keys,
                                                backfill_success));
    EXPECT_FALSE(backfill_success);
}

TEST_F(MetaStorageBackendManagerTest, TestParallelRecoverDoesNotReviveDeletedKey) {
    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "3");
    ScopedEnv batch_size("KVCM_RECOVER_FETCH_BATCH_SIZE", "1");
    ScopedEnv location_limit("KVCM_RECOVER_MAX_LOCATIONS_PER_KEY", "1");
    auto config = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
    config->SetStorageUri("redis://localhost:6379/?persistent_type=async_redis&client_max_pool_size=3");
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("parallel", config));

    std::promise<void> resume;
    auto source = std::make_unique<PausedRecoverBackend>(resume.get_future().share(), 2);
    std::future<void> both_read = source->snapshot_ready.get_future();
    ASSERT_EQ(EC_OK, source->Init("parallel", config));
    BatchMetaData seed = MakeBatch({11, 12});
    seed.batch_locations[0]["extra"] = MakeLocation("extra", "uri");
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              source->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    mgr.persistent_backend_ = std::move(source);
    ASSERT_EQ(EC_OK, mgr.Open());
    ASSERT_EQ(std::future_status::ready, both_read.wait_for(std::chrono::seconds(5)));
    EXPECT_EQ(3u, mgr.recoverer_->worker_count_);
    EXPECT_EQ(2u, mgr.recoverer_->workers_.size());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.Delete(nullptr, {11}));
    EXPECT_EQ(1u, mgr.deleted_keys_.count(11));

    resume.set_value();
    ASSERT_NO_FATAL_FAILURE(WaitRunning(mgr));
    EXPECT_EQ(1, mgr.recoverer_->backfilled_keys_.load());
    EXPECT_EQ(0, mgr.recoverer_->skipped_dirty_keys_.load()); // Tombstone takes precedence over the location limit.
    EXPECT_TRUE(mgr.deleted_keys_.empty());
    CacheLocationMapVector maps;
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}), mgr.cache_backend_->GetLocations(nullptr, {11, 12}, maps));
    ASSERT_EQ(2u, maps.size());
    EXPECT_EQ(1u, maps[1].count("loc_12"));
}

class ShardedRecoverTest : public MetaStorageBackendManagerTest {
protected:
    void SetUp() override {
        MetaStorageBackendManagerTest::SetUp();
        auto source = std::make_unique<ShardedRecoverBackend>();
        backend_ = source.get();
        ASSERT_NO_FATAL_FAILURE(InitRecoveringPair(mgr_, std::move(source), false));
        const BatchMetaData seed = MakeBatch({1, 2, 3, 4, 5, 6, 7, 8});
        ASSERT_EQ(std::vector<ErrorCode>(8, EC_OK),
                  backend_->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
        mgr_.deleted_keys_.insert(404);
        mgr_.recoverer_ = mgr_.CreateRecoverer();
    }

    void OnBackfill(std::function<bool(KeyType)> check) {
        auto backfill = [fill = mgr_.CreateRecoverer()->backfill_, check](const KeyTypeVec &keys,
                                                                          const CacheLocationMapVector &locations,
                                                                          const PropertyMapVector &properties,
                                                                          const std::vector<ErrorCode> &results,
                                                                          int64_t &skipped_dirty_keys,
                                                                          bool &success) {
            const int64_t count = fill(keys, locations, properties, results, skipped_dirty_keys, success);
            success = success && check(keys.front());
            return count;
        };
        mgr_.recoverer_ = std::make_unique<MetaAsyncRecoverer>(
            "recover", *backend_, 2, backfill, [this] { mgr_.OnRecoverComplete(); });
    }

    void CheckCached(const KeyTypeVec &keys) {
        EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr_.GetRecoverState());
        EXPECT_TRUE(mgr_.deleted_keys_.empty());
        CacheLocationMapVector maps;
        ASSERT_EQ(std::vector<ErrorCode>(keys.size(), EC_OK), mgr_.cache_backend_->GetLocations(nullptr, keys, maps));
        for (size_t i = 0; i < keys.size(); ++i) {
            EXPECT_EQ(1u, maps.at(i).count("loc_" + std::to_string(keys[i])));
        }
    }

    void CheckAborted() {
        EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr_.GetRecoverState());
        EXPECT_EQ(1u, mgr_.deleted_keys_.count(404));
        if (mgr_.recoverer_) {
            EXPECT_EQ(MetaAsyncRecoverer::State::kAborted, mgr_.recoverer_->state_.load());
            EXPECT_TRUE(mgr_.recoverer_->workers_.empty() && !mgr_.recoverer_->coordinator_.joinable());
        }
    }

    static constexpr std::chrono::seconds timeout{5};
    ScopedEnv workers_{"KVCM_RECOVER_WORKER_COUNT", "2"};
    ScopedEnv scan_{"KVCM_RECOVER_SCAN_COUNT", "2"};
    ScopedEnv batch_{"KVCM_RECOVER_FETCH_BATCH_SIZE", "1"};
    MetaStorageBackendManager mgr_;
    ShardedRecoverBackend *backend_ = nullptr;
};

TEST_F(ShardedRecoverTest, GroupPressurePausesRecoveryWithoutDroppingKeys) {
    backend_->page_ = [](int32_t shard, const std::string &, std::string &, KeyTypeVec &keys) {
        keys.push_back(shard + 5);
        return EC_OK;
    };
    MetaCacheSizing sizing{1, 0};
    sizing.enable_index_watermarks = true;
    auto group = std::make_shared<GroupCacheBudget>(sizing);
    mgr_.cache_budget_ = std::make_shared<MetaCacheBudget>(group);
    auto cache = NewLRUCache(kCacheMiB, 0);
    ASSERT_EQ(EC_OK, cache->Insert("held", nullptr, &kNoopCacheItemHelper, 950000));
    mgr_.cache_budget_->Bind(cache);
    group->Refresh();
    ASSERT_TRUE(mgr_.cache_budget_->WriteStopped());
    auto result = std::async(std::launch::async, [this] { return mgr_.recoverer_->TEST_RunSync(); });
    EXPECT_EQ(std::future_status::timeout, result.wait_for(std::chrono::milliseconds(150)));
    EXPECT_EQ(0, mgr_.recoverer_->backfilled_keys_.load());
    cache->Erase("held");
    group->Refresh();
    ASSERT_TRUE(result.get());
    CheckCached({1, 2, 3, 4, 5, 6, 7, 8});
}

TEST_F(ShardedRecoverTest, ParallelScanAndRead) {
    std::mutex mutex;
    std::condition_variable cv;
    std::set<std::thread::id> scans, reads;
    auto meet = [&](std::set<std::thread::id> &threads) {
        std::unique_lock<std::mutex> lock(mutex);
        threads.insert(std::this_thread::get_id());
        cv.notify_all();
        return cv.wait_for(lock, timeout, [&] { return threads.size() == 2; });
    };
    backend_->page_ = [&](int32_t shard, const std::string &, std::string &, KeyTypeVec &keys) {
        EXPECT_EQ(1u, mgr_.recoverer_->workers_.size());
        EXPECT_TRUE(meet(scans));
        keys.push_back(shard + 5);
        return EC_OK;
    };
    backend_->read_ = [&](KeyType) { return meet(reads); };
    ASSERT_TRUE(mgr_.recoverer_->TEST_RunSync());
    EXPECT_EQ(1u, scans.count(std::this_thread::get_id()));
    EXPECT_EQ(scans, reads);
    EXPECT_EQ(6, backend_->checks_.load());
    EXPECT_EQ(8, mgr_.recoverer_->estimated_total_keys_);
    CheckCached({1, 2, 3, 4, 5, 6, 7, 8});
}

class ScanFallbackTest : public ShardedRecoverTest, public testing::WithParamInterface<int32_t> {};

TEST_P(ScanFallbackTest, FallsBackToScanPipeline) {
    const int32_t count = GetParam();
    backend_->shards_ = [count](int) { return count; };
    backend_->probe_ec_ = EC_UNIMPLEMENTED;
    backend_->estimate_.clear();
    const std::thread::id coordinator = std::this_thread::get_id();
    backend_->read_ = [&](KeyType) { return std::this_thread::get_id() != coordinator; };
    ASSERT_TRUE(mgr_.recoverer_->TEST_RunSync());
    EXPECT_EQ(0, mgr_.recoverer_->estimated_total_keys_);
    EXPECT_TRUE(mgr_.recoverer_->scan_eof_);
    EXPECT_EQ(count > 1 ? 1 : 0, backend_->probes_);
    EXPECT_EQ(0, backend_->pages_.load());
    CheckCached({1, 2, 3, 4, 5, 6, 7, 8});
}
INSTANTIATE_TEST_SUITE_P(ShardedRecover, ScanFallbackTest, testing::Values(-1, 0, 1, 4));

TEST_F(ShardedRecoverTest, InlineScanSkipsShardProbe) {
    ScopedEnv single("KVCM_RECOVER_WORKER_COUNT", "1");
    ASSERT_TRUE(mgr_.CreateRecoverer()->TEST_RunSync());
    EXPECT_EQ(0, backend_->checks_.load());
    CheckCached({1, 2, 3, 4, 5, 6, 7, 8});
}

TEST_F(ShardedRecoverTest, LastBatchFailurePreservesGrowthRestart) {
    mgr_.deleted_keys_.insert(3);
    CacheLocationMapVector hot(1);
    hot[0].emplace("new", MakeLocation("new", "current"));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr_.cache_backend_->Put(nullptr, {4}, hot, PropertyMapVector(1)));

    std::promise<void> last_attempt;
    backend_->shards_ = [&](int check) {
        if (check == 2) {
            EXPECT_EQ(std::future_status::ready, last_attempt.get_future().wait_for(timeout));
        }
        return check == 1 ? 4 : 6;
    };
    int attempts = 0;
    OnBackfill([&](KeyType key) {
        if (key == 1 && ++attempts == 10) {
            MetaAsyncRecoverer &recoverer = *mgr_.recoverer_;
            std::unique_lock<std::mutex> lock(recoverer.mutex_);
            last_attempt.set_value();
            EXPECT_TRUE(
                recoverer.not_empty_.wait_for(lock, timeout, [&] { return recoverer.changed_shard_count_ == 6; }));
        }
        return key != 1 || attempts > 10;
    });
    ASSERT_TRUE(mgr_.recoverer_->TEST_RunSync());
    EXPECT_EQ(11, attempts);
    EXPECT_EQ(6, mgr_.recoverer_->completed_shards_.load());
    EXPECT_EQ(4, mgr_.recoverer_->backfilled_keys_.load());
    CheckCached({1, 2, 5, 6});
    CacheLocationMapVector maps;
    ASSERT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}), mgr_.cache_backend_->GetLocations(nullptr, {3, 4}, maps));
    ASSERT_EQ(1u, maps.at(1).size());
    EXPECT_EQ(1u, maps[1].count("new"));
}

TEST_F(ShardedRecoverTest, ShrinkToOneRestartsWithScan) {
    backend_->shards_ = [](int check) { return check <= 5 ? 4 : 1; };
    ASSERT_TRUE(mgr_.recoverer_->TEST_RunSync());
    EXPECT_EQ(4, backend_->pages_.load());
    EXPECT_TRUE(mgr_.recoverer_->scan_eof_);
    EXPECT_EQ(7, backend_->checks_.load());
    CheckCached({1, 2, 3, 4, 5, 6, 7, 8});
}

TEST_F(ShardedRecoverTest, TopologyChangesAtFinalCheckExhaustRetries) {
    int32_t current = 4;
    backend_->shards_ = [&](int) {
        if (mgr_.recoverer_->completed_shards_ == current) {
            ++current;
        }
        return current;
    };
    EXPECT_FALSE(mgr_.recoverer_->TEST_RunSync());
    EXPECT_EQ(8, current);
    EXPECT_EQ(4 + 5 + 6 + 7, backend_->pages_.load());
    CheckAborted();
}

class ShardedControlTest : public ShardedRecoverTest, public testing::WithParamInterface<bool> {};

TEST_P(ShardedControlTest, StopDuringProbeOrCloseDuringRetry) {
    const bool probe = GetParam();
    MetaAsyncRecoverer &recoverer = *mgr_.recoverer_;
    std::promise<void> entered;
    const std::thread::id caller = std::this_thread::get_id();
    std::once_flag pause;
    backend_->shards_ = [&](int check) {
        EXPECT_NE(caller, std::this_thread::get_id());
        if (probe || recoverer.shard_count_ == 6) {
            std::call_once(pause, [&] {
                std::unique_lock<std::mutex> lock(recoverer.mutex_);
                entered.set_value();
                EXPECT_TRUE(recoverer.not_empty_.wait_for(lock, timeout, [&] { return !recoverer.IsRunning(); }));
            });
        }
        return check == 1 ? 4 : 6;
    };
    ASSERT_TRUE(recoverer.Start());
    EXPECT_EQ(std::future_status::ready, entered.get_future().wait_for(timeout));
    if (probe) {
        recoverer.Stop();
        EXPECT_EQ(0, backend_->probes_);
    } else {
        ASSERT_EQ(EC_OK, mgr_.Close());
        EXPECT_EQ(nullptr, mgr_.recoverer_);
    }
    CheckAborted();
}

class ShardedRetryTest : public ShardedRecoverTest, public testing::WithParamInterface<std::string> {};

TEST_P(ShardedRetryTest, PageBatchAndFinalCheckHaveIndependentBudgets) {
    const std::string &failure = GetParam();
    int pages = 0, reads = 0, final_checks = 0;
    backend_->page_ = [&](int32_t shard, const std::string &cursor, std::string &next, KeyTypeVec &keys) {
        if (failure == "page") {
            return EC_ERROR;
        }
        if (shard == 0 && cursor == SCAN_BASE_CURSOR) {
            keys.clear();
            next = "second";
        } else if (shard == 0 && ++pages < 10) {
            EXPECT_EQ("second", cursor);
            return EC_ERROR;
        }
        return EC_OK;
    };
    backend_->read_ = [&](KeyType key) { return key != 1 || (++reads == 10 && failure != "batch"); };
    backend_->shards_ = [&](int check) {
        if (mgr_.recoverer_->completed_shards_ == 4) {
            return ++final_checks < 10 || failure == "final" ? -1 : 4;
        }
        return check > 1 && failure == "page" ? -1 : 4;
    };
    backend_->estimate_ = "invalid";
    EXPECT_EQ(failure.empty(), mgr_.recoverer_->TEST_RunSync());
    EXPECT_EQ(0, mgr_.recoverer_->estimated_total_keys_);
    EXPECT_GE(backend_->pages_.load(), 10);
    EXPECT_EQ(failure == "page" ? 0 : 10, reads);
    EXPECT_EQ(failure.empty() || failure == "final" ? 10 : 0, final_checks);
    if (failure.empty()) {
        CheckCached({1, 2, 3, 4});
    } else {
        CheckAborted();
    }
}
INSTANTIATE_TEST_SUITE_P(ShardedRecover, ShardedRetryTest, testing::Values("", "page", "batch", "final"));

TEST_F(MetaStorageBackendManagerTest, TestRecoverProgress) {
    using State = MetaAsyncRecoverer::State;
    for (State state : {State::kRunning, State::kAborted}) {
        EXPECT_EQ("12.5%", MetaAsyncRecoverer::FormatProgress(state, 1, 8, 2, 4));
        EXPECT_EQ("99.9%", MetaAsyncRecoverer::FormatProgress(state, 9, 8, 0, 0));
        EXPECT_EQ("33.3%", MetaAsyncRecoverer::FormatProgress(state, 7, 0, 1, 3));
        EXPECT_EQ("99.9%", MetaAsyncRecoverer::FormatProgress(state, 0, 0, 4, 4));
        EXPECT_EQ("N/A", MetaAsyncRecoverer::FormatProgress(state, 7, 0, 0, 0));
    }
    EXPECT_EQ("100.0%", MetaAsyncRecoverer::FormatProgress(State::kCompleted, 0, 0, 0, 0));
}

TEST_F(MetaStorageBackendManagerTest, TestInlineRecoveryUsesOnlyCoordinator) {
    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "4");
    auto config = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
    config->SetStorageUri("redis://localhost:6379/?persistent_type=redis&client_max_pool_size=1");
    for (bool async : {false, true}) {
        SCOPED_TRACE(async);
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_OK, mgr.Init("inline", config));
        auto source = std::make_unique<ScriptedRecoverPersistentBackend>(0, 1, false);
        ScriptedRecoverPersistentBackend *backend = source.get();
        mgr.persistent_backend_ = std::move(source);
        mgr.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
        const std::unique_ptr<MetaAsyncRecoverer> recoverer = mgr.CreateRecoverer();
        if (async) {
            ASSERT_TRUE(recoverer->Start());
            recoverer->Wait();
            EXPECT_NE(std::this_thread::get_id(), backend->scan_thread_);
        } else {
            ASSERT_TRUE(recoverer->TEST_RunSync());
            EXPECT_EQ(std::this_thread::get_id(), backend->scan_thread_);
        }
        EXPECT_EQ(backend->scan_thread_, backend->get_thread_);
        EXPECT_EQ(1, backend->list_calls());
        EXPECT_EQ(2, backend->get_calls());
        EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
    }
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverConfigurationBounds) {
    auto check = [](const char *type,
                    const char *pool,
                    const char *worker_count,
                    const char *scan_count,
                    const char *batch_size,
                    const char *shard_mb,
                    size_t expected_workers,
                    int64_t expected_scan,
                    size_t expected_batch,
                    int64_t expected_mb) {
        ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", worker_count);
        ScopedEnv scan("KVCM_RECOVER_SCAN_COUNT", scan_count);
        ScopedEnv batch("KVCM_RECOVER_FETCH_BATCH_SIZE", batch_size);
        ScopedEnv bandwidth("KVCM_RECOVER_SHARD_MAX_MB_PER_SEC", shard_mb);
        auto config = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
        config->SetStorageUri(std::string("redis://localhost:6379/?persistent_type=") + type + pool);
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_OK, mgr.Init("bounds", config));
        const std::unique_ptr<MetaAsyncRecoverer> recoverer = mgr.CreateRecoverer();
        EXPECT_EQ(expected_workers, recoverer->worker_count_);
        EXPECT_EQ(expected_scan, recoverer->scan_count_);
        EXPECT_EQ(expected_batch, recoverer->fetch_batch_size_);
        EXPECT_EQ(expected_mb * 1024 * 1024, recoverer->max_bytes_per_sec_);
    };
    check("async_redis", "", nullptr, nullptr, nullptr, nullptr, 16, 4096, 256, 48);
    check("async_redis", "", "32", nullptr, nullptr, nullptr, 32, 4096, 256, 48);
    check("redis", "&client_max_pool_size=2147483647", nullptr, nullptr, nullptr, nullptr, 16, 4096, 256, 48);
    check("redis", "&client_max_pool_size=2147483647", "100", "20000", "4096", "10241", 32, 16384, 2048, 10240);
    check("async_redis", "&client_max_pool_size=2", "0", "-1", "0", "-1", 1, 1, 1, 0);
    check("redis", "&client_max_pool_size=1", "8", "7", "3", "0", 1, 7, 3, 0);
    check("redis", "&client_max_pool_size=2", "8", "7", "3", "1", 2, 7, 3, 1);
    check("async_redis", "&client_max_pool_size=4", "8", "7", "3", "48", 4, 7, 3, 48);
    check("async_redis", "&client_max_pool_size=16", "32", "bad", "bad", "bad", 16, 4096, 256, 48);
    check("redis", "&client_max_pool_size=0", "32", "7", "3", nullptr, 32, 7, 3, 48);
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverEstimateBatchBytes) {
    auto loc = std::make_shared<CacheLocation>();
    loc->set_location_specs({LocationSpec(), LocationSpec()});
    const CacheLocationMapVector locations{{{"id", loc}, {"empty", nullptr}}};
    PropertyMapVector properties{{{"p", ""}}};
    auto bytes = [&] { return MetaAsyncRecoverer::EstimateBatchBytes({1}, locations, properties); };
    EXPECT_EQ(0, MetaAsyncRecoverer::EstimateBatchBytes({}, {}, {}));
    const int64_t base = bytes();
    auto data = std::make_shared<KvMetaObjectUserData>();
    data->userdata2 = "payload";
    loc->set_object_user_data(data);
    loc->set_cache_key_meta("meta");
    EXPECT_EQ(base + 7 + 8, bytes());
    loc->set_id("id");
    loc->set_location_specs({LocationSpec(), LocationSpec("name", std::string(4096, 'u'))});
    properties[0]["p"] = std::string(2048, 'v');
    EXPECT_EQ(base + 7 + 8 + 2 + 4 + 4096 + 2048, bytes());
}

TEST_F(ShardedRecoverTest, BandwidthReservations) {
    ScopedEnv bandwidth("KVCM_RECOVER_SHARD_MAX_MB_PER_SEC", "1");
    const std::unique_ptr<MetaAsyncRecoverer> recoverer = mgr_.CreateRecoverer();
    constexpr int64_t mb = 1024 * 1024;
    int64_t first = 0, second = 0;
    EXPECT_EQ(1000100, recoverer->ReserveBatchTime(100, mb, &first));
    EXPECT_EQ(1500100, recoverer->ReserveBatchTime(200, mb / 2, &first));
    EXPECT_EQ(1000200, recoverer->ReserveBatchTime(200, mb, &second));
    EXPECT_EQ(1000100, recoverer->ReserveBatchTime(100, mb, nullptr));
    EXPECT_EQ(2000100, recoverer->ReserveBatchTime(200, mb, nullptr));
    EXPECT_EQ(3000001, recoverer->ReserveBatchTime(3000000, 1, nullptr));
    EXPECT_EQ(INT64_MAX, recoverer->ReserveBatchTime(INT64_MAX - 10, INT64_MAX, nullptr));
    ScopedEnv unlimited("KVCM_RECOVER_SHARD_MAX_MB_PER_SEC", "0");
    EXPECT_EQ(0, mgr_.CreateRecoverer()->ReserveBatchTime(100, mb, nullptr));
}

TEST_P(ShardedControlTest, StopScanOrShrinkOnIscanErrorInterruptsBandwidthWait) {
    ScopedEnv bandwidth("KVCM_RECOVER_SHARD_MAX_MB_PER_SEC", "1");
    // Keep the 1.5 MiB pacing payload admissible on the 2 MiB test shard.
    ScopedEnv shard_limit("KVCM_RECOVER_MAX_KEY_SHARD_PERCENT", "80");
    const bool sharded = GetParam();
    BatchMetaData large = MakeBatch({9});
    large.batch_locations[0]["loc_9"] = MakeLocation("loc_9", std::string(1024 * 1024, 'u'));
    large.batch_properties[0]["p0"] = std::string(512 * 1024, 'v');
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              backend_->Put(nullptr, large.batch_keys, large.batch_locations, large.batch_properties));

    std::promise<void> last_shard, shrink, backfilled;
    std::atomic<int> failures{0};
    backend_->shards_ = [&](int) { return !sharded ? 0 : (failures == 0 ? 4 : 2); };
    // Shard 0 waits on its large batch while the other worker reaches the removed shard.
    backend_->page_ = [&](int32_t shard, const std::string &, std::string &, KeyTypeVec &keys) {
        if (mgr_.recoverer_->shard_count_ == 2) {
            keys = {shard + 5};
        } else if (shard == 0) {
            keys = {9};
        } else if (shard == 3) {
            if (failures == 0) {
                last_shard.set_value();
                EXPECT_EQ(std::future_status::ready, shrink.get_future().wait_for(timeout));
            }
            ++failures;
            return EC_ERROR;
        }
        return EC_OK;
    };
    OnBackfill([&](KeyType key) {
        if (key == 9) {
            backfilled.set_value();
        }
        return true;
    });
    MetaAsyncRecoverer &recoverer = *mgr_.recoverer_;
    ASSERT_TRUE(recoverer.Start());
    EXPECT_EQ(std::future_status::ready, backfilled.get_future().wait_for(timeout));
    if (sharded) {
        EXPECT_EQ(std::future_status::ready, last_shard.get_future().wait_for(timeout));
    }
    std::future<void> done = std::async(std::launch::async, [&] { recoverer.Wait(); });
    EXPECT_EQ(std::future_status::timeout, done.wait_for(std::chrono::milliseconds(50)));
    EXPECT_EQ(sharded, recoverer.scan_next_allowed_us_ == 0);
    const std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    if (sharded) {
        EXPECT_EQ(3, backend_->checks_.load());
        shrink.set_value();
    } else {
        recoverer.Stop();
    }
    done.get();
    EXPECT_EQ(0, recoverer.skipped_dirty_keys_.load());
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::milliseconds(750));
    if (sharded) {
        EXPECT_EQ(1, failures.load());
        EXPECT_EQ(2, recoverer.completed_shards_.load());
        CheckCached({2, 3, 5, 6, 9});
    } else {
        CheckAborted();
    }
}
INSTANTIATE_TEST_SUITE_P(ShardedRecover, ShardedControlTest, testing::Bool());

TEST_F(MetaStorageBackendManagerTest, TestBatchFailureWakesFullRecoverQueue) {
    class PagedBackend : public MetaLocalBackend {
    public:
        PagedBackend(std::shared_future<void> fail, std::shared_future<void> resume)
            : fail_(std::move(fail)), resume_(std::move(resume)) {}

        ErrorCode ListKeys(RequestContext *,
                           const std::string &cursor,
                           int64_t limit,
                           std::string &next,
                           KeyTypeVec &keys) noexcept override {
            EXPECT_EQ(1, limit);
            EXPECT_EQ(std::to_string(scans_), cursor);
            keys.push_back(++scans_);
            next = scans_ == 8 ? SCAN_BASE_CURSOR : std::to_string(scans_);
            if (scans_ == 7) {
                seventh_scan_.set_value();
            }
            return EC_OK;
        }

        std::vector<ErrorCode> Get(RequestContext *,
                                   const KeyTypeVec &keys,
                                   CacheLocationMapVector &locations,
                                   PropertyMapVector &properties) noexcept override {
            EXPECT_TRUE(locations.empty());
            EXPECT_TRUE(properties.empty());
            locations.resize(keys.size());
            properties.resize(keys.size());
            if (keys == KeyTypeVec{1}) {
                ++attempts_;
                fail_.wait();
                return {EC_ERROR};
            }
            if (keys == KeyTypeVec{2}) {
                second_read_.set_value();
                resume_.wait();
            } else {
                ADD_FAILURE() << "consumed a queued batch after failure";
            }
            return {EC_OK};
        }

        bool WaitForBackpressure() {
            const std::chrono::seconds timeout(5);
            return second_read_.get_future().wait_for(timeout) == std::future_status::ready &&
                   seventh_scan_.get_future().wait_for(timeout) == std::future_status::ready;
        }

    private:
        std::promise<void> seventh_scan_;
        std::promise<void> second_read_;
        std::shared_future<void> fail_;
        std::shared_future<void> resume_;
        int scans_ = 0;
        int attempts_ = 0;
    };

    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "3");
    ScopedEnv scan("KVCM_RECOVER_SCAN_COUNT", "1");
    MetaStorageBackendManager mgr;
    std::promise<void> fail;
    std::promise<void> resume;
    auto source = std::make_unique<PagedBackend>(fail.get_future().share(), resume.get_future().share());
    PagedBackend *backend = source.get();
    ASSERT_NO_FATAL_FAILURE(InitRecoveringPair(mgr, std::move(source), false));
    mgr.deleted_keys_.insert(404);
    mgr.recoverer_ = mgr.CreateRecoverer();
    MetaAsyncRecoverer &recoverer = *mgr.recoverer_;
    ASSERT_TRUE(recoverer.Start());
    ASSERT_TRUE(backend->WaitForBackpressure());
    {
        // Two reads are in flight, four pages are queued and page seven cannot be enqueued.
        std::unique_lock<std::mutex> lock(recoverer.mutex_);
        EXPECT_EQ(2u, recoverer.workers_.size());
        EXPECT_EQ(4u, recoverer.batches_.size());
        fail.set_value();
        EXPECT_TRUE(recoverer.not_empty_.wait_for(
            lock, std::chrono::seconds(5), [&] { return recoverer.state_ == MetaAsyncRecoverer::State::kAborted; }));
    }
    resume.set_value();
    recoverer.Wait();
    EXPECT_EQ(10, backend->attempts_);
    EXPECT_EQ(7, backend->scans_);
    EXPECT_FALSE(recoverer.scan_eof_);
    EXPECT_EQ(0, recoverer.backfilled_keys_.load());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
    EXPECT_EQ(1u, mgr.deleted_keys_.count(404));
}

TEST_F(MetaStorageBackendManagerTest, TestCloseCancelsRecoveryAfterScanEof) {
    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "2");
    MetaStorageBackendManager mgr;
    std::promise<void> resume;
    auto source = std::make_unique<PausedRecoverBackend>(resume.get_future().share(), 1);
    std::future<void> snapshot = source->snapshot_ready.get_future();
    ASSERT_NO_FATAL_FAILURE(InitRecoveringPair(mgr, std::move(source), false));
    const BatchMetaData seed = MakeBatch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              mgr.persistent_backend_->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    mgr.deleted_keys_.insert(404);
    mgr.recoverer_ = mgr.CreateRecoverer();
    MetaAsyncRecoverer &recoverer = *mgr.recoverer_;
    ASSERT_TRUE(recoverer.Start());
    ASSERT_EQ(std::future_status::ready, snapshot.wait_for(std::chrono::seconds(5)));
    {
        std::unique_lock<std::mutex> lock(recoverer.mutex_);
        ASSERT_TRUE(recoverer.not_empty_.wait_for(lock, std::chrono::seconds(5), [&] { return recoverer.scan_eof_; }));
    }
    std::future<ErrorCode> close = std::async(std::launch::async, [&] { return mgr.Close(); });
    {
        std::unique_lock<std::mutex> lock(recoverer.mutex_);
        EXPECT_TRUE(recoverer.not_empty_.wait_for(
            lock, std::chrono::seconds(5), [&] { return recoverer.state_ == MetaAsyncRecoverer::State::kAborted; }));
    }
    resume.set_value();
    EXPECT_EQ(EC_OK, close.get());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
    EXPECT_EQ(1u, mgr.deleted_keys_.count(404));
}

TEST_F(MetaStorageBackendManagerTest, TestStopWaitsForStartedCompletionCallback) {
    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "2");
    ScriptedRecoverPersistentBackend source(0, 0, false);
    std::promise<void> entered;
    std::promise<void> release;
    std::future<void> resume = release.get_future();
    std::atomic<bool> finished{false};
    auto backfill = [](const KeyTypeVec &keys,
                       const CacheLocationMapVector &,
                       const PropertyMapVector &,
                       const std::vector<ErrorCode> &,
                       int64_t &,
                       bool &success) {
        success = true;
        return keys.size();
    };
    MetaAsyncRecoverer recoverer("stop", source, 3, backfill, [&] {
        entered.set_value();
        EXPECT_EQ(std::future_status::ready, resume.wait_for(std::chrono::seconds(5)));
        finished.store(true);
    });
    ASSERT_TRUE(recoverer.Start());
    ASSERT_EQ(std::future_status::ready, entered.get_future().wait_for(std::chrono::seconds(5)));
    {
        std::lock_guard<std::mutex> lock(recoverer.mutex_);
        EXPECT_EQ(MetaAsyncRecoverer::State::kCompleted, recoverer.state_.load());
    }
    std::promise<void> stopping;
    std::future<bool> stopped = std::async(std::launch::async, [&] {
        stopping.set_value();
        recoverer.Stop();
        return finished.load();
    });
    stopping.get_future().wait();
    EXPECT_EQ(std::future_status::timeout, stopped.wait_for(std::chrono::seconds(0)));
    release.set_value();
    EXPECT_TRUE(stopped.get());
    EXPECT_EQ(MetaAsyncRecoverer::State::kCompleted, recoverer.state_.load());
    EXPECT_FALSE(recoverer.coordinator_.joinable());
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverCallbackExceptionsJoinThreads) {
    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "2");
    for (bool fail_backfill : {true, false}) {
        SCOPED_TRACE(fail_backfill);
        MetaStorageBackendManager mgr;
        ScriptedRecoverPersistentBackend source(0, 0, false);
        bool completion_called = false;
        auto backfill = [fail_backfill](const KeyTypeVec &keys,
                                        const CacheLocationMapVector &,
                                        const PropertyMapVector &,
                                        const std::vector<ErrorCode> &,
                                        int64_t &,
                                        bool &success) {
            if (fail_backfill) {
                throw std::runtime_error("backfill");
            }
            success = true;
            return keys.size();
        };
        MetaAsyncRecoverer recoverer("exception", source, 3, backfill, [&] {
            completion_called = true;
            if (!fail_backfill) {
                throw std::runtime_error("on_complete");
            }
            mgr.OnRecoverComplete();
        });
        ASSERT_TRUE(recoverer.Start());
        recoverer.Wait();
        EXPECT_EQ(1, source.get_calls());
        EXPECT_EQ(!fail_backfill, completion_called);
        EXPECT_EQ(MetaAsyncRecoverer::State::kAborted, recoverer.state_.load());
        EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
        EXPECT_FALSE(recoverer.coordinator_.joinable());
        EXPECT_TRUE(recoverer.workers_.empty());
    }
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverRetriesNonInitialCursor) {
    class CursorBackend : public ScriptedRecoverPersistentBackend {
    public:
        using ScriptedRecoverPersistentBackend::ScriptedRecoverPersistentBackend;

        ErrorCode ListKeys(RequestContext *ctx,
                           const std::string &cursor,
                           int64_t limit,
                           std::string &next,
                           KeyTypeVec &keys) noexcept override {
            if (!advanced_) {
                EXPECT_EQ(SCAN_BASE_CURSOR, cursor);
                advanced_ = true;
                next = "42";
                return EC_OK;
            }
            EXPECT_EQ("42", cursor);
            return ScriptedRecoverPersistentBackend::ListKeys(ctx, cursor, limit, next, keys);
        }

    private:
        bool advanced_ = false;
    };

    MetaStorageBackendManager mgr;
    auto source = std::make_unique<CursorBackend>(1, 0, false);
    CursorBackend *backend = source.get();
    mgr.persistent_backend_ = std::move(source);
    mgr.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
    ASSERT_TRUE(mgr.CreateRecoverer()->TEST_RunSync());
    EXPECT_EQ(2, backend->list_calls());
    EXPECT_EQ(1, backend->get_calls());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverFailureKeepsFallbackAndTombstones) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<ScriptedRecoverPersistentBackend>(/*scan_failures*/ 10,
                                                                         /*get_failures*/ 0,
                                                                         /*malformed_get*/ false);
    auto *persistent_ptr = persistent.get();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    mgr.deleted_keys_.insert(404);

    EXPECT_FALSE(mgr.CreateRecoverer()->TEST_RunSync());

    EXPECT_EQ(10, persistent_ptr->list_calls());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
    EXPECT_EQ(1u, mgr.deleted_keys_.count(404));
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverMalformedGetDoesNotPublishPartialCache) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<ScriptedRecoverPersistentBackend>(/*scan_failures*/ 0,
                                                                         /*get_failures*/ 0,
                                                                         /*malformed_get*/ true);
    auto *persistent_ptr = persistent.get();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);

    EXPECT_FALSE(mgr.CreateRecoverer()->TEST_RunSync());

    EXPECT_EQ(10, persistent_ptr->get_calls());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
}

TEST_F(MetaStorageBackendManagerTest, RecoverSkipsOnlyKeysExceedingEnabledLimits) {
    ScopedEnv batch_size("KVCM_RECOVER_FETCH_BATCH_SIZE", "1");
    const std::string path = GetPrivateTestRuntimeDataPath() + "recover_limits";
    const std::string instance = "recover_limits";
    const KeyVector keys{1, 2, 3};
    BatchMetaData seed = MakeBatch(keys);
    for (int i = 0; i < 256; ++i) {
        const std::string id = std::to_string(i);
        seed.batch_locations[1][id] = MakeLocation(id, "uri");
    }
    seed.batch_properties[2]["large"] = std::string(400 * 1024, 'x');
    MetaDummyBackend persistent;
    ASSERT_EQ(EC_OK, persistent.Init(instance, MakeSingleConfig(path)));
    ASSERT_EQ(EC_OK, persistent.Open());
    ASSERT_EQ(std::vector<ErrorCode>(3, EC_OK),
              persistent.Put(nullptr, keys, seed.batch_locations, seed.batch_properties));
    ASSERT_EQ(EC_OK, persistent.Close());

    for (const std::pair<bool, bool> &limits : {std::pair{true, true}, {false, true}, {true, false}, {false, false}}) {
        const bool check_locations = limits.first;
        const bool check_shard = limits.second;
        SCOPED_TRACE(testing::PrintToString(limits));
        ScopedEnv location_limit("KVCM_RECOVER_MAX_LOCATIONS_PER_KEY", check_locations ? "256" : "0");
        ScopedEnv shard_limit("KVCM_RECOVER_MAX_KEY_SHARD_PERCENT", check_shard ? "33" : "0");
        std::shared_ptr<MetaStorageBackendConfig> config = MakeDualConfig(path);
        config->SetStorageUri(config->GetStorageUri() + "&capacity=4&num_shard_bits=2");
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_OK, mgr.Init(instance, config));
        ASSERT_EQ(EC_OK, mgr.Open());
        ASSERT_NO_FATAL_FAILURE(WaitRunning(mgr));
        EXPECT_EQ(check_locations + check_shard, mgr.recoverer_->skipped_dirty_keys_.load());

        CacheLocationMapVector locations;
        PropertyMapVector properties;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, check_locations ? EC_NOENT : EC_OK, check_shard ? EC_NOENT : EC_OK}),
                  mgr.cache_backend_->Get(nullptr, keys, locations, properties));
        EXPECT_EQ(1u, locations[0].count("loc_1"));
        ASSERT_EQ(std::vector<ErrorCode>(3, EC_OK), mgr.persistent_backend_->Get(nullptr, keys, locations, properties));
        EXPECT_EQ(257u, locations[1].size());
        EXPECT_EQ(seed.batch_properties[2].at("large"), properties[2].at("large"));
        ASSERT_EQ(EC_OK, mgr.Close());
    }
}

TEST_F(MetaStorageBackendManagerTest, RecoverRetriesNormalKeyWhenLocalShardIsFull) {
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
    auto cache = std::make_unique<MetaLocalBackend>();
    auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
    ASSERT_EQ(EC_OK, cache->Init("recover_full", config));
    ASSERT_EQ(EC_OK, cache->Open());
    ASSERT_EQ(EC_OK, persistent->Init("recover_full", config));
    ASSERT_EQ(EC_OK, persistent->Open());
    BatchMetaData seed = MakeBatch({1});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              persistent->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    BatchMetaData occupied = MakeBatch({2});
    occupied.batch_locations[0]["second"] = MakeLocation("second", "uri");
    occupied.batch_properties[0]["occupied"] = std::string(8192, 'x');
    size_t entry_bytes = 0;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              cache->PutIfAbsent(nullptr, occupied.batch_keys, occupied.batch_locations, occupied.batch_properties));
    ASSERT_GT(cache->GetMemUsage(), 0u);
    cache->cache_->SetCapacity(cache->GetMemUsage());
    ASSERT_TRUE(cache->EstimateEntrySize(seed.batch_locations[0], seed.batch_properties[0], entry_bytes));
    ASSERT_LE(entry_bytes * 100, cache->GetMaxEntrySize() * 33);
    ASSERT_EQ(std::vector<ErrorCode>{EC_NOSPC},
              cache->PutIfAbsent(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));

    MetaStorageBackendManager mgr;
    DeferredRecoverPersistentBackend &source = *persistent;
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::move(cache);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    auto recoverer = mgr.CreateRecoverer();
    EXPECT_FALSE(recoverer->TEST_RunSync());
    EXPECT_EQ(0, recoverer->skipped_dirty_keys_.load());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
    EXPECT_EQ(std::vector<KeyTypeVec>(10, seed.batch_keys), source.full_get_keys);
    CacheLocationMapVector locations;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.cache_backend_->GetLocations(nullptr, seed.batch_keys, locations));
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverRetriesSameBatchUntilFullyBackfilled) {
    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "2");
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<ScriptedRecoverPersistentBackend>(/*scan_failures*/ 2,
                                                                         /*get_failures*/ 1,
                                                                         /*malformed_get*/ false);
    auto *persistent_ptr = persistent.get();
    auto cache = std::make_unique<FlakyRecoverCacheBackend>(/*put_failures*/ 1);
    auto *cache_ptr = cache.get();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::move(cache);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    mgr.deleted_keys_.insert(404);

    ASSERT_TRUE(mgr.CreateRecoverer()->TEST_RunSync());

    // First Get fails, then the first cache fill fails. Neither attempt may
    // rescan or advance the cursor; only the third complete attempt publishes
    // the retained batch and clears Recover-time tombstones.
    EXPECT_EQ(3, persistent_ptr->list_calls());
    EXPECT_EQ(3, persistent_ptr->get_calls());
    EXPECT_EQ(2, cache_ptr->put_calls());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
    EXPECT_TRUE(mgr.deleted_keys_.empty());
}

// Run with jemalloc preloaded to exercise the production resolver and actual
// recovery-loop placement. Ordinary non-jemalloc test builds skip this case.
TEST_F(MetaStorageBackendManagerTest, TestRecoverArenaRotationAndRetryWithJemalloc) {
    using Control = int (*)(const char *, void *, size_t *, void *, size_t);
    auto ctl = reinterpret_cast<Control>(dlsym(RTLD_DEFAULT, "mallctl"));
    if (!ctl) {
        GTEST_SKIP() << "requires jemalloc LD_PRELOAD";
    }
    unsigned count = 0, original = 0;
    size_t size = sizeof(count);
    ASSERT_EQ(0, ctl("opt.narenas", &count, &size, nullptr, 0));
    const char *percpu = nullptr;
    size = sizeof(percpu);
    ASSERT_EQ(0, ctl("opt.percpu_arena", &percpu, &size, nullptr, 0));
    if (count < 2 || !percpu || std::string(percpu) != "disabled") {
        GTEST_SKIP() << "requires multiple automatic arenas and disabled percpu_arena";
    }
    size = sizeof(original);
    ASSERT_EQ(0, ctl("thread.arena", &original, &size, nullptr, 0));

    class RecordingBackend : public MetaLocalBackend {
    public:
        explicit RecordingBackend(Control control) : control_(control) {}
        ErrorCode ListKeys(RequestContext *,
                           const std::string &,
                           const int64_t,
                           std::string &cursor,
                           KeyTypeVec &keys) noexcept override {
            ++scans;
            cursor = scans == 3 ? "0" : "more";
            keys = scans == 1 ? KeyTypeVec{} : KeyTypeVec{scans};
            return EC_OK;
        }
        std::vector<ErrorCode> Get(RequestContext *,
                                   const KeyTypeVec &keys,
                                   CacheLocationMapVector &locations,
                                   PropertyMapVector &properties) noexcept override {
            unsigned arena = 0;
            size_t size = sizeof(arena);
            EXPECT_EQ(0, control_("thread.arena", &arena, &size, nullptr, 0));
            observed.push_back(arena);
            locations.resize(keys.size());
            properties.resize(keys.size());
            return std::vector<ErrorCode>(keys.size(), observed.size() == 1 ? EC_ERROR : EC_OK);
        }
        Control control_;
        int scans = 0;
        std::vector<unsigned> observed;
    };

    ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "1");
    for (bool enabled : {true, false}) {
        ScopedEnv env("KVCM_RECOVER_ARENA_ROTATION_ENABLED", enabled ? "true" : "false");
        MetaStorageBackendManager mgr;
        auto backend = std::make_unique<RecordingBackend>(ctl);
        auto *record = backend.get();
        mgr.persistent_backend_ = std::move(backend);
        mgr.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
        ASSERT_TRUE(mgr.CreateRecoverer()->TEST_RunSync());
        EXPECT_EQ(3, record->scans);
        const unsigned first = enabled && original >= count ? 0 : original;
        EXPECT_EQ(record->observed, (std::vector<unsigned>{first, first, enabled ? (first + 1) % count : first}));
        EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
        unsigned restored = 0;
        size = sizeof(restored);
        ASSERT_EQ(0, ctl("thread.arena", &restored, &size, nullptr, 0));
        EXPECT_EQ(original, restored);
    }
}

TEST_F(MetaStorageBackendManagerTest, TestMalformedWriteShapesFailClosed) {
    const KeyVector keys{1, 2};
    BatchMetaData batch = MakeBatch(keys);
    const LocationIdsPerKey location_ids{{"a"}, {"b"}};

    MetaStorageBackendManager malformed_persistent;
    malformed_persistent.persistent_backend_ = std::make_unique<MalformedPersistentWriteBackend>();
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), malformed_persistent.Put(request_context_.get(), batch));
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), malformed_persistent.Upsert(request_context_.get(), batch));
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), malformed_persistent.Delete(request_context_.get(), keys));
    int32_t reclaimed = -1;
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}),
              malformed_persistent.Delete(request_context_.get(), keys, location_ids, reclaimed));
    EXPECT_EQ(0, reclaimed);

    MetaStorageBackendManager malformed_cache;
    malformed_cache.persistent_backend_ = std::make_unique<WellFormedPersistentWriteBackend>();
    malformed_cache.cache_backend_ = std::make_unique<MalformedCacheWriteBackend>();
    malformed_cache.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), malformed_cache.Put(request_context_.get(), batch));
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), malformed_cache.Upsert(request_context_.get(), batch));
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}), malformed_cache.Delete(request_context_.get(), keys));
    reclaimed = -1;
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}),
              malformed_cache.Delete(request_context_.get(), keys, location_ids, reclaimed));
    EXPECT_EQ(0, reclaimed);
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverDeleteTombstonesOnlyCommittedKeys) {
    MetaStorageBackendManager mgr;
    mgr.persistent_backend_ = std::make_unique<MixedDeletePersistentBackend>();
    mgr.cache_backend_ = std::make_unique<PassthroughDeleteCacheBackend>();
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);

    const KeyVector keys{1, 2};
    EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_OK}), mgr.Delete(request_context_.get(), keys));
    EXPECT_EQ(0u, mgr.deleted_keys_.count(1));
    EXPECT_EQ(1u, mgr.deleted_keys_.count(2));
}

TEST_F(MetaStorageBackendManagerTest, CompactReadsPreserveRecoveryFallbackAndDeletedKeyFiltering) {
    MetaStorageBackendManager manager;
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
    manager.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    manager.cache_backend_ = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, manager.persistent_backend_->Init("view_persistent", config));
    ASSERT_EQ(EC_OK, manager.cache_backend_->Init("view_cache", config));
    ASSERT_EQ(EC_OK, manager.persistent_backend_->Open());
    ASSERT_EQ(EC_OK, manager.cache_backend_->Open());
    const std::string id = "kvs#event_report_l1p5#hbm#127.0.0.1:1";
    const std::string old_uri = "event_report://127.0.0.1:1/hbm?s_v=old&size=7";
    const std::string new_uri = "event_report://127.0.0.1:1/hbm?s_v=new&size=8";
    auto old = std::make_shared<CacheLocation>(id,
                                               CLS_SERVING,
                                               DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                               1,
                                               std::vector<LocationSpec>{LocationSpec("spec", old_uri)});
    auto current = std::make_shared<CacheLocation>(id,
                                                   CLS_SERVING,
                                                   DataStorageType::DATA_STORAGE_TYPE_EVENT_REPORT_L1P5,
                                                   1,
                                                   std::vector<LocationSpec>{LocationSpec("spec", new_uri)});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              manager.persistent_backend_->Put(
                  nullptr, {1, 2, 3}, CacheLocationMapVector(3, {{id, old}}), PropertyMapVector(3)));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              manager.cache_backend_->Put(nullptr, {1}, {{{id, current}}}, PropertyMapVector(1)));
    manager.deleted_keys_.insert(3);
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    const KeyType keys[]{1, 2, 3, 4};
    CompactLocationsPerKey locations;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT, EC_NOENT}),
              manager.GetLocationValuesCompact(nullptr, keys, 4, locations));
    ASSERT_TRUE(locations.IsValid(4));
    ASSERT_EQ(1u, locations[0].size());
    ASSERT_EQ(1u, locations[1].size());
    EXPECT_EQ(new_uri, locations.values[0]->SpecUriString(0));
    EXPECT_EQ(old_uri, locations.values[1]->SpecUriString(0));
    EXPECT_TRUE(locations[2].empty());
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_NOENT, EC_NOENT}),
              manager.GetLocationValuesCompact(nullptr, keys, 4, locations));
    ASSERT_TRUE(locations.IsValid(4));
    ASSERT_EQ(1u, locations[0].size());
    EXPECT_EQ(new_uri, locations.values[0]->SpecUriString(0));
    EXPECT_TRUE(locations[1].empty());
    EXPECT_EQ(EC_OK, manager.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestTargetedRecoveryReadDoesNotOverwriteCacheHitWithPersistentData) {
    MetaStorageBackendManager mgr;
    auto backend_config = std::make_shared<MetaStorageBackendConfig>();
    mgr.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    mgr.cache_backend_ = std::make_unique<MetaLocalBackend>();
    ASSERT_EQ(EC_OK, mgr.persistent_backend_->Init("targeted_persistent", backend_config));
    ASSERT_EQ(EC_OK, mgr.cache_backend_->Init("targeted_cache", backend_config));
    ASSERT_EQ(EC_OK, mgr.persistent_backend_->Open());
    ASSERT_EQ(EC_OK, mgr.cache_backend_->Open());
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);

    const KeyVector persistent_keys{77, 78};
    CacheLocationMapVector persistent_locations(2);
    persistent_locations[0].emplace("missing", MakeLocation("missing", "persistent_missing"));
    persistent_locations[0].emplace("present", MakeLocation("present", "persistent_stale"));
    persistent_locations[1].emplace("only_persistent", MakeLocation("only_persistent", "persistent_fallback"));
    PropertyMapVector properties(2);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              mgr.persistent_backend_->Put(request_context_.get(), persistent_keys, persistent_locations, properties));

    CacheLocationMapVector cache_locations(1);
    cache_locations[0].emplace("present", MakeLocation("present", "cache_current"));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.cache_backend_->Put(request_context_.get(), {77}, cache_locations, PropertyMapVector(1)));

    LocationsPerKey locations;
    const LocationIdsPerKey requested_ids{{"missing", "present"}, {"only_persistent"}};
    const auto results = mgr.GetLocations(request_context_.get(), persistent_keys, requested_ids, locations);
    ASSERT_EQ(2u, results.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}), results[0]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), results[1]);
    ASSERT_EQ(2u, locations.size());
    ASSERT_EQ(2u, locations[0].size());
    EXPECT_FALSE(locations[0][0]);
    ASSERT_TRUE(locations[0][1]);
    EXPECT_EQ("cache_current", locations[0][1]->SpecUriString(0));
    ASSERT_EQ(1u, locations[1].size());
    ASSERT_TRUE(locations[1][0]);
    EXPECT_EQ("persistent_fallback", locations[1][0]->SpecUriString(0));

    locations.clear();
    std::vector<ErrorCode> key_error_codes;
    const KeyVector status_keys{77, 78, 79};
    const LocationIdsPerKey status_ids{{"missing", "present"}, {"only_persistent"}, {"absent"}};
    const auto status_results =
        mgr.GetLocationsWithKeyStatus(request_context_.get(), status_keys, status_ids, locations, key_error_codes);
    ASSERT_EQ(3u, status_results.size());
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}), status_results[0]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}), status_results[1]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}), status_results[2]);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}), key_error_codes);
    ASSERT_EQ(3u, locations.size());
    ASSERT_TRUE(locations[0][1]);
    EXPECT_EQ("cache_current", locations[0][1]->SpecUriString(0));
    ASSERT_TRUE(locations[1][0]);
    EXPECT_EQ("persistent_fallback", locations[1][0]->SpecUriString(0));
    EXPECT_FALSE(locations[2][0]);

    ASSERT_EQ(EC_OK, mgr.cache_backend_->Close());
    ASSERT_EQ(EC_OK, mgr.persistent_backend_->Close());
}

// --- Put/Get: CacheLocation serialization round-trip --------------------------

TEST_F(MetaStorageBackendManagerTest, TestPutAndGetLocationsRoundTrip) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_put_get";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_put", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    KeyVector keys = {1, 2, 3};
    auto batch = MakeBatch(keys);
    auto put_ecs = mgr.Put(request_context_.get(), batch);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), put_ecs);

    // New API stores locations separately from properties — verify locations
    // are populated in batch_locations (already set by MakeBatch) and that the
    // Put call did not corrupt them.
    for (size_t i = 0; i < keys.size(); ++i) {
        const std::string loc_id = "loc_" + std::to_string(keys[i]);
        ASSERT_EQ(1u, batch.batch_locations[i].size());
        ASSERT_TRUE(batch.batch_locations[i].count(loc_id) > 0)
            << "location missing in batch_locations for key=" << keys[i];
    }

    // GetLocations must deserialize back into the same (id, uri) pairs.
    CacheLocationMapVector out_locations;
    auto get_ecs = mgr.GetLocations(request_context_.get(), keys, out_locations);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), get_ecs);
    ASSERT_EQ(keys.size(), out_locations.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const std::string loc_id = "loc_" + std::to_string(keys[i]);
        ASSERT_EQ(1u, out_locations[i].size());
        auto it = out_locations[i].find(loc_id);
        ASSERT_TRUE(it != out_locations[i].end());
        ASSERT_EQ("uri_" + std::to_string(keys[i]), it->second->SpecUriString(0));
    }

    LocationsPerKey location_values;
    auto get_value_ecs = mgr.GetLocationValues(request_context_.get(), {1, 404, 3}, location_values);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}), get_value_ecs);
    ASSERT_EQ(3u, location_values.size());
    ASSERT_EQ(1u, location_values[0].size());
    EXPECT_EQ("loc_1", location_values[0].front()->id());
    EXPECT_TRUE(location_values[1].empty());
    ASSERT_EQ(1u, location_values[2].size());
    EXPECT_EQ("loc_3", location_values[2].front()->id());

    // Block-level properties should be preserved alongside the location fields.
    PropertyMapVector field_maps;
    auto field_ecs = mgr.GetProperties(nullptr, keys, {"p0"}, field_maps);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), field_ecs);
    for (size_t i = 0; i < keys.size(); ++i) {
        ASSERT_EQ("p0_" + std::to_string(keys[i]), field_maps[i].at("p0"));
    }

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Location-field Delete + empty-key reclamation ----------------------------

TEST_F(MetaStorageBackendManagerTest, TestDeleteLocationFieldsReclaimsEmptyKeys) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_delete_fields";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_del", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    KeyVector keys = {10, 20};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Put(request_context_.get(), batch));

    // Delete the sole location of each key -> keys become empty and should be
    // reclaimed by MaybeReclaimEmptyKeys.
    LocationIdsPerKey location_ids = {{"loc_10"}, {"loc_20"}};
    int32_t reclaimed = 0;
    auto del_ecs = mgr.Delete(nullptr, keys, location_ids, reclaimed);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), del_ecs);
    ASSERT_EQ(2, reclaimed);

    // After reclaim both keys must be gone.
    std::vector<bool> exists_vec;
    auto exists_ecs = mgr.Exists(nullptr, keys, exists_vec);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), exists_ecs);
    ASSERT_EQ((std::vector<bool>{false, false}), exists_vec);

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Cross-batch APIs ---------------------------------------------------------

TEST_F(MetaStorageBackendManagerTest, TestListKeysAndRandomSample) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_listkeys";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_list", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    KeyVector keys = {100, 200, 300};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), mgr.Put(request_context_.get(), batch));

    // ListKeys eventually surfaces every key.
    std::set<KeyType> seen;
    std::string cursor = SCAN_BASE_CURSOR;
    for (int i = 0; i < 20 && seen.size() < keys.size(); ++i) {
        std::string next;
        KeyTypeVec out;
        ASSERT_EQ(EC_OK, mgr.ListKeys(nullptr, cursor, /*limit*/ 50, next, out));
        for (auto k : out) {
            seen.insert(k);
        }
        cursor = next;
        if (cursor == SCAN_BASE_CURSOR) {
            break;
        }
    }
    for (auto k : keys) {
        ASSERT_TRUE(seen.count(k) > 0) << "missing key=" << k;
    }

    // RandomSample should return at most `count` keys from the set above.
    KeyTypeVec sampled;
    ASSERT_EQ(EC_OK, mgr.RandomSample(nullptr, /*count*/ 1, sampled));
    ASSERT_LE(sampled.size(), 1u);

    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestListKeysKeepsBackendAcrossRecoveryTransition) {
    class ScanBackend : public MetaLocalBackend {
    public:
        struct Page {
            std::string cursor;
            std::string next_cursor;
            KeyTypeVec keys;
        };

        explicit ScanBackend(std::vector<Page> pages) : pages_(std::move(pages)) {}

        ErrorCode ListKeys(RequestContext *,
                           const std::string &cursor,
                           int64_t,
                           std::string &out_next_cursor,
                           KeyTypeVec &out_keys) noexcept override {
            if (page_index_ == pages_.size() || cursor != pages_[page_index_].cursor) {
                return EC_BADARGS;
            }
            const auto &page = pages_[page_index_++];
            out_next_cursor = page.next_cursor;
            out_keys = page.keys;
            return EC_OK;
        }

        size_t page_index() const { return page_index_; }

    private:
        std::vector<Page> pages_;
        size_t page_index_ = 0;
    };

    for (const std::string redis_cursor : {"1", "999999"}) {
        SCOPED_TRACE(redis_cursor);
        MetaStorageBackendManager mgr;
        auto persistent = std::make_unique<ScanBackend>(std::vector<ScanBackend::Page>{
            {SCAN_BASE_CURSOR, redis_cursor, {11}}, {redis_cursor, SCAN_BASE_CURSOR, {12}}});
        auto cache = std::make_unique<ScanBackend>(
            std::vector<ScanBackend::Page>{{SCAN_BASE_CURSOR, "1", {21}}, {"1", SCAN_BASE_CURSOR, {22}}});
        auto *persistent_ptr = persistent.get();
        auto *cache_ptr = cache.get();
        mgr.persistent_backend_ = std::move(persistent);
        mgr.cache_backend_ = std::move(cache);
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);

        std::string cursor = SCAN_BASE_CURSOR;
        std::string next_cursor;
        KeyTypeVec keys;
        ASSERT_EQ(EC_OK, mgr.ListKeys(nullptr, cursor, 1, next_cursor, keys));
        EXPECT_EQ(KeyTypeVec{11}, keys);
        EXPECT_EQ("p:" + redis_cursor, next_cursor);

        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        cursor = std::move(next_cursor);
        ASSERT_EQ(EC_OK, mgr.ListKeys(nullptr, cursor, 1, next_cursor, keys));
        EXPECT_EQ(KeyTypeVec{12}, keys);
        EXPECT_EQ(SCAN_BASE_CURSOR, next_cursor);
        EXPECT_EQ(2u, persistent_ptr->page_index());
        EXPECT_EQ(0u, cache_ptr->page_index());

        cursor = std::move(next_cursor);
        ASSERT_EQ(EC_OK, mgr.ListKeys(nullptr, cursor, 1, next_cursor, keys));
        EXPECT_EQ(KeyTypeVec{21}, keys);
        EXPECT_EQ("c:1", next_cursor);
        cursor = std::move(next_cursor);
        ASSERT_EQ(EC_OK, mgr.ListKeys(nullptr, cursor, 1, next_cursor, keys));
        EXPECT_EQ(KeyTypeVec{22}, keys);
        EXPECT_EQ(SCAN_BASE_CURSOR, next_cursor);
        EXPECT_EQ(2u, cache_ptr->page_index());
    }
}

TEST_F(MetaStorageBackendManagerTest, TestGroupLruMaintenanceViewDuringAndAfterRecovery) {
    MetaStorageBackendManager mgr;
    mgr.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    mgr.cache_backend_ = std::make_unique<MetaLocalBackend>();
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    config->SetStorageUri("local://?capacity=64&num_shard_bits=0&sample_times=1");
    ASSERT_EQ(EC_OK, mgr.persistent_backend_->Init("persistent", config));
    ASSERT_EQ(EC_OK, mgr.cache_backend_->Init("cache", config));
    ASSERT_EQ(EC_OK, mgr.persistent_backend_->Open());
    ASSERT_EQ(EC_OK, mgr.cache_backend_->Open());
    auto persisted = MakeBatch({1, 2});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              mgr.persistent_backend_->Put(
                  nullptr, persisted.batch_keys, persisted.batch_locations, persisted.batch_properties));
    auto hot = MakeBatch({2});
    hot.batch_locations[0] = {{"hot", MakeLocation("hot", "hot-uri")}};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.cache_backend_->Put(nullptr, hot.batch_keys, hot.batch_locations, hot.batch_properties));
    mgr.recover_state_ = MetaStorageBackendManager::RecoverState::kRecover;
    std::vector<int64_t> before, after;
    CacheLocationMapVector locations;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.cache_backend_->GetLastAccessTimesForMaintenance(nullptr, {2}, before));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}),
              mgr.GetLocationMapsForMaintenance(nullptr, {1, 2, 3}, locations));
    EXPECT_EQ(1, locations[0].count("loc_1"));
    EXPECT_EQ(1, locations[1].count("hot"));
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}),
              mgr.cache_backend_->GetLocationMapsForMaintenance(nullptr, {1}, locations));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.cache_backend_->GetLastAccessTimesForMaintenance(nullptr, {2}, after));
    EXPECT_EQ(before, after);
    KeyVector sampled;
    ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(&mgr, 10, sampled));
    EXPECT_EQ((KeyVector{1, 2}), sampled);
    mgr.recover_state_ = MetaStorageBackendManager::RecoverState::kRunning;
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}), mgr.GetLocationMapsForMaintenance(nullptr, {1, 2}, locations));
    ASSERT_EQ(EC_OK, SampleReclaimKeysForTest(&mgr, 10, sampled));
    EXPECT_EQ((KeyVector{2}), sampled);
    ASSERT_EQ(EC_OK, mgr.cache_backend_->Close());
    ASSERT_EQ(EC_OK, mgr.persistent_backend_->Close());
}

TEST_F(MetaStorageBackendManagerTest, TestGroupLruMaintenanceRejectsMalformedAndFailedReads) {
    for (const bool malformed : {false, true}) {
        MetaStorageBackendManager mgr;
        auto failure = std::make_unique<MaintenanceReadFailureBackend>();
        failure->malformed = malformed;
        mgr.persistent_backend_ = std::move(failure);
        auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        ASSERT_EQ(EC_OK, mgr.persistent_backend_->Init("failure", config));
        ASSERT_EQ(EC_OK, mgr.persistent_backend_->Open());
        CacheLocationMapVector locations;
        EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}),
                  mgr.GetLocationMapsForMaintenance(nullptr, {1, 2}, locations));
        EXPECT_EQ(2, locations.size());
        mgr.cache_backend_ = std::make_unique<MetaLocalBackend>();
        ASSERT_EQ(EC_OK, mgr.cache_backend_->Init("empty-cache", config));
        ASSERT_EQ(EC_OK, mgr.cache_backend_->Open());
        mgr.recover_state_ = MetaStorageBackendManager::RecoverState::kRecover;
        EXPECT_EQ((std::vector<ErrorCode>{EC_ERROR, EC_ERROR}),
                  mgr.GetLocationMapsForMaintenance(nullptr, {1, 2}, locations));
        ASSERT_EQ(EC_OK, mgr.cache_backend_->Close());
        ASSERT_EQ(EC_OK, mgr.persistent_backend_->Close());
    }
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceScanUsesCacheWithoutPersistentFallback) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_maintenance_scan";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_maintenance", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    auto batch = MakeBatch({777});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.persistent_backend_->Put(nullptr, batch.batch_keys, batch.batch_locations, batch.batch_properties));
    auto cache_batch = MakeBatch({888});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.cache_backend_->Put(
                  nullptr, cache_batch.batch_keys, cache_batch.batch_locations, cache_batch.batch_properties));

    std::vector<bool> cache_exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->Exists(nullptr, {777}, cache_exists));
    ASSERT_EQ((std::vector<bool>{false}), cache_exists);

    MaintenanceScanBatch scan_batch;
    ASSERT_EQ(EC_OK, mgr.ScanLocationsForMaintenance(nullptr, SCAN_BASE_CURSOR, 10, scan_batch));
    ASSERT_EQ((KeyVector{888}), scan_batch.keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), scan_batch.location_results);
    ASSERT_EQ(1u, scan_batch.locations.size());
    ASSERT_TRUE(scan_batch.locations[0].count("loc_888") > 0);

    MaintenanceScanBatch recovery_batch;
    ASSERT_EQ(EC_OK, mgr.ScanPersistentLocationsForRecovery(nullptr, SCAN_BASE_CURSOR, 10, recovery_batch));
    ASSERT_EQ((KeyVector{777}), recovery_batch.keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), recovery_batch.location_results);
    ASSERT_EQ(1u, recovery_batch.locations.size());
    ASSERT_TRUE(recovery_batch.locations[0].count("loc_777") > 0);

    cache_exists.clear();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->Exists(nullptr, {777}, cache_exists));
    EXPECT_EQ((std::vector<bool>{false}), cache_exists);

    CacheLocationMapVector authoritative_locations;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.GetLocationsFromPrimary(nullptr, {777}, authoritative_locations));
    ASSERT_EQ(1u, authoritative_locations.size());
    ASSERT_TRUE(authoritative_locations.front().count("loc_777") > 0);

    // An authoritative read remains side-effect free. Ordinary GC also leaves
    // Running cache misses alone instead of filling the cache from Redis-only metadata.
    cache_exists.clear();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->Exists(nullptr, {777}, cache_exists));
    EXPECT_EQ((std::vector<bool>{false}), cache_exists);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.EnsureCacheForGc(nullptr, {777}));
    cache_exists.clear();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->Exists(nullptr, {777}, cache_exists));
    EXPECT_EQ((std::vector<bool>{false}), cache_exists);
    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceScanUsesPersistentForSingleBackend) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_maintenance_scan_single";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_maintenance_single", MakeSingleConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());

    auto batch = MakeBatch({999});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    MaintenanceScanBatch scan_batch;
    ASSERT_EQ(EC_OK, mgr.ScanLocationsForMaintenance(nullptr, SCAN_BASE_CURSOR, 10, scan_batch));
    ASSERT_EQ((KeyVector{999}), scan_batch.keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), scan_batch.location_results);
    ASSERT_EQ(1u, scan_batch.locations.size());
    ASSERT_TRUE(scan_batch.locations.front().count("loc_999") > 0);
    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceDeleteMirrorsPersistentAndHotWithoutReceiptState) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_maintenance_delete";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_maintenance_delete", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    auto batch = MakeBatch({888});
    batch.batch_locations[0].emplace("loc_second", MakeLocation("loc_second", "uri_second"));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    int32_t reclaimed_count = 0;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.DeleteLocationsForMaintenance(
                  request_context_.get(), {888}, {{"loc_888"}}, reclaimed_count, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(0, reclaimed_count);

    CacheLocationMapVector hot_locations;
    CacheLocationMapVector persistent_locations;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->GetLocations(nullptr, {888}, hot_locations));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.persistent_backend_->GetLocations(nullptr, {888}, persistent_locations));
    ASSERT_EQ(1u, hot_locations.size());
    ASSERT_EQ(1u, persistent_locations.size());
    EXPECT_EQ(0u, hot_locations[0].count("loc_888"));
    EXPECT_EQ(0u, persistent_locations[0].count("loc_888"));
    EXPECT_EQ(1u, hot_locations[0].count("loc_second"));
    EXPECT_EQ(1u, persistent_locations[0].count("loc_second"));

    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK}),
        mgr.DeleteLocationsForMaintenance(
            request_context_.get(), {888}, {{"loc_second"}}, reclaimed_count, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(1, reclaimed_count);
    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceDeleteBlocksPausedRecoverySnapshot) {
    for (const bool memory_primary : {false, true}) {
        SCOPED_TRACE(memory_primary);
        MetaStorageBackendManager mgr;
        // Releasing the promise on early exit also unblocks the recovery thread.
        std::promise<void> resume;
        auto persistent = std::make_unique<PausedRecoverBackend>(resume.get_future().share(), 1);
        auto ready = persistent->snapshot_ready.get_future();
        InitRecoveringPair(mgr, std::move(persistent), memory_primary);
        const auto old = MakeBatch({889});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.persistent_backend_->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        mgr.recoverer_ = mgr.CreateRecoverer();
        ASSERT_TRUE(mgr.recoverer_->Start());
        ASSERT_EQ(std::future_status::ready, ready.wait_for(std::chrono::seconds(2)));

        int32_t reclaimed_count = 0;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.DeleteLocationsForMaintenance(
                      nullptr, {889}, {{"loc_889"}}, reclaimed_count, mgr.UseLocalPrimaryForMaintenance()));
        EXPECT_EQ(1, reclaimed_count);
        EXPECT_EQ(1u, mgr.deleted_keys_.count(889));
        resume.set_value();
        mgr.recoverer_->Wait();

        EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
        EXPECT_TRUE(mgr.deleted_keys_.empty());
        CacheLocationMapVector remaining;
        EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.GetLocations(nullptr, {889}, remaining));
    }
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverMaintenanceAllowsOnlineRecreateBeforeDeleteIsDrained) {
    for (const bool memory_primary : {false, true}) {
        SCOPED_TRACE(memory_primary);
        MetaStorageBackendManager mgr;
        auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
        auto *backup = persistent.get();
        InitRecoveringPair(mgr, std::move(persistent), memory_primary);
        const auto old = MakeBatch({889});
        const auto untouched = MakeBatch({890});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  backup->MetaLocalBackend::Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  backup->MetaLocalBackend::Put(
                      nullptr, untouched.batch_keys, untouched.batch_locations, untouched.batch_properties));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));

        int32_t reclaimed = 0;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.DeleteLocationsForMaintenance(
                      nullptr, {889}, {{"loc_889"}}, reclaimed, mgr.UseLocalPrimaryForMaintenance()));
        EXPECT_EQ(1, reclaimed);
        ASSERT_EQ(1u, backup->writes.size());
        EXPECT_EQ(1u, mgr.deleted_keys_.count(889));
        CacheLocationMapVector maps;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backup->MetaLocalBackend::GetLocations(nullptr, {889}, maps));
        EXPECT_EQ(1u, maps[0].count("loc_889")); // DEL has not executed

        // All recovery fallback APIs must distinguish deleted 889 from an
        // ordinary cold key 890, including the key-status read used by RMW.
        PropertyMapVector properties;
        const std::vector<ErrorCode> expected{EC_NOENT, EC_OK};
        EXPECT_EQ(expected, mgr.Get(nullptr, {889, 890}, maps, properties));
        EXPECT_TRUE(maps[0].empty());
        EXPECT_TRUE(properties[0].empty());
        EXPECT_EQ(1u, maps[1].count("loc_890"));
        EXPECT_EQ(expected, mgr.GetLocations(nullptr, {889, 890}, maps));
        LocationsPerKey values;
        EXPECT_EQ(expected, mgr.GetLocationValues(nullptr, {889, 890}, values));
        LocationIdsPerKey ids;
        EXPECT_EQ(expected, mgr.GetLocationIds(nullptr, {889, 890}, ids));
        EXPECT_TRUE(ids[0].empty());
        EXPECT_EQ(expected, mgr.GetProperties(nullptr, {889, 890}, {"p0"}, properties));
        std::vector<bool> exists;
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Exists(nullptr, {889, 890}, exists));
        EXPECT_EQ((std::vector<bool>{false, true}), exists);
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}, {EC_OK}}),
                  mgr.GetLocations(nullptr, {889, 890}, {{"loc_889"}, {"loc_890"}}, values));
        std::vector<ErrorCode> key_ecs;
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}, {EC_OK}}),
                  mgr.GetLocationsWithKeyStatus(nullptr, {889, 890}, {{"loc_889"}, {"loc_890"}}, values, key_ecs));
        EXPECT_EQ(expected, key_ecs);

        auto replacement = MakeBatch({889});
        replacement.batch_locations[0].clear();
        replacement.batch_locations[0]["new_location"] = MakeLocation("new_location", "new_uri");
        replacement.batch_properties[0].clear();
        replacement.batch_properties[0]["new_property"] = "new_value";
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Upsert(nullptr, replacement));
        EXPECT_EQ(0, backup->sync_calls);
        ASSERT_EQ(2u, backup->writes.size()); // accepted before DEL consumption
        EXPECT_EQ(1u, mgr.deleted_keys_.count(889));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.Get(nullptr, {889}, maps, properties));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("new_location"));
        EXPECT_EQ(0u, properties[0].count("p0"));
        EXPECT_EQ("new_value", properties[0].at("new_property"));
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT, EC_OK}}),
                  mgr.GetLocationsWithKeyStatus(nullptr, {889}, {{"loc_889", "new_location"}}, values, key_ecs));
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, key_ecs); // new hot key wins over its tombstone
        int64_t skipped_dirty_keys = 0;
        bool backfill_success = false;
        EXPECT_EQ(0,
                  mgr.BackfillKeysToCache(old.batch_keys,
                                          old.batch_locations,
                                          old.batch_properties,
                                          {EC_OK},
                                          256,
                                          33,
                                          skipped_dirty_keys,
                                          backfill_success));
        EXPECT_TRUE(backfill_success);
        EXPECT_EQ(0, skipped_dirty_keys);
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.EnsureCacheForGc(nullptr, {889}));

        backup->Drain();
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backup->MetaLocalBackend::GetLocations(nullptr, {889}, maps));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("new_location"));
        ScopedEnv workers("KVCM_RECOVER_WORKER_COUNT", "1");
        ASSERT_TRUE(mgr.CreateRecoverer()->TEST_RunSync());
        EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
        EXPECT_TRUE(mgr.deleted_keys_.empty());
        EXPECT_EQ(memory_primary, mgr.UseLocalPrimaryForMaintenance());
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.GetLocations(nullptr, {889}, maps));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("new_location"));
    }
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverMaintenancePartialDeleteDefersOnlyMissingHotKey) {
    for (const bool memory_primary : {false, true}) {
        SCOPED_TRACE(memory_primary);
        MetaStorageBackendManager mgr;
        InitRecoveringPair(mgr, std::make_unique<MetaLocalBackend>(), memory_primary);
        auto seed = MakeBatch({891, 892, 893});
        seed.batch_locations[0]["sibling"] = MakeLocation("sibling", "sibling_uri");
        seed.batch_locations[1]["sibling"] = MakeLocation("sibling", "sibling_uri");
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
                  mgr.persistent_backend_->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
        // Backfill runs before the GC for the last two keys. The first key
        // has disappeared from hot between discovery and execution.
        int64_t skipped_dirty_keys = 0;
        bool backfill_success = false;
        ASSERT_EQ(2,
                  mgr.BackfillKeysToCache({892, 893},
                                          {seed.batch_locations[1], seed.batch_locations[2]},
                                          {seed.batch_properties[1], seed.batch_properties[2]},
                                          {EC_OK, EC_OK},
                                          256,
                                          33,
                                          skipped_dirty_keys,
                                          backfill_success));
        EXPECT_TRUE(backfill_success);
        EXPECT_EQ(0, skipped_dirty_keys);
        std::vector<int64_t> before;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->GetLastAccessTimesForMaintenance(nullptr, {892}, before));
        int32_t reclaimed = 0;
        EXPECT_EQ((std::vector<ErrorCode>{EC_OUT_OF_LIMIT, EC_OK, EC_OK}),
                  mgr.DeleteLocationsForMaintenance(nullptr,
                                                    {891, 892, 893},
                                                    {{"loc_891"}, {"loc_892"}, {"loc_893"}},
                                                    reclaimed,
                                                    mgr.UseLocalPrimaryForMaintenance()));
        EXPECT_EQ(1, reclaimed);
        EXPECT_EQ(0u, mgr.deleted_keys_.count(891));
        EXPECT_EQ(0u, mgr.deleted_keys_.count(892));
        EXPECT_EQ(1u, mgr.deleted_keys_.count(893));
        std::vector<int64_t> after;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->GetLastAccessTimesForMaintenance(nullptr, {892}, after));
        EXPECT_EQ(before, after);
        CacheLocationMapVector maps;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT}),
                  mgr.persistent_backend_->GetLocations(nullptr, {891, 892, 893}, maps));
        EXPECT_EQ(2u, maps[0].size());
        EXPECT_EQ(1u, maps[1].size());
        EXPECT_EQ(1u, maps[1].count("sibling"));
        EXPECT_EQ(0,
                  mgr.BackfillKeysToCache({892},
                                          {seed.batch_locations[1]},
                                          {seed.batch_properties[1]},
                                          {EC_OK},
                                          256,
                                          33,
                                          skipped_dirty_keys,
                                          backfill_success));
        EXPECT_TRUE(backfill_success);
        EXPECT_EQ(0, skipped_dirty_keys);
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->GetLocations(nullptr, {892}, maps));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("sibling"));
        EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.cache_backend_->GetLocations(nullptr, {893}, maps));
    }
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverMaintenanceDeleteFailuresKeepRetryableState) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
    auto *backup = persistent.get();
    auto cache = std::make_unique<RecoverFailureLocal>();
    auto *hot = cache.get();
    InitRecoveringPair(mgr, std::move(persistent), false, std::move(cache));
    const auto seed = MakeBatch({894});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              backup->MetaLocalBackend::Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              hot->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    backup->delete_error = EC_TIMEOUT;
    int32_t reclaimed = 0;
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT},
              mgr.DeleteLocationsForMaintenance(
                  nullptr, {894}, {{"loc_894"}}, reclaimed, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(0, reclaimed);
    EXPECT_TRUE(mgr.deleted_keys_.empty());
    CacheLocationMapVector maps;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, hot->GetLocations(nullptr, {894}, maps));

    backup->delete_error = EC_OK;
    hot->fail_delete = true;
    EXPECT_EQ(std::vector<ErrorCode>{EC_ERROR},
              mgr.DeleteLocationsForMaintenance(
                  nullptr, {894}, {{"loc_894"}}, reclaimed, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(0, reclaimed);
    EXPECT_EQ(1u, mgr.deleted_keys_.count(894));
    backup->Drain();
    hot->fail_delete = false;
    // The persistent copy is now absent, but its hot copy still needs cleanup.
    backup->delete_error = EC_NOENT;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK},
              mgr.DeleteLocationsForMaintenance(
                  nullptr, {894}, {{"loc_894"}}, reclaimed, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(1, reclaimed);
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, hot->GetLocations(nullptr, {894}, maps));
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverTombstoneDoesNotHideHotReadFailure) {
    MetaStorageBackendManager mgr;
    auto cache = std::make_unique<RecoverFailureLocal>();
    auto *hot = cache.get();
    InitRecoveringPair(mgr, std::make_unique<MetaLocalBackend>(), false, std::move(cache));
    mgr.deleted_keys_.insert(895);
    hot->fail_reads = true;
    CacheLocationMapVector maps;
    PropertyMapVector properties;
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, mgr.Get(nullptr, {895}, maps, properties));
    std::vector<bool> exists;
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, mgr.Exists(nullptr, {895}, exists));
    auto write = MakeBatch({895});
    EXPECT_EQ(std::vector<ErrorCode>{EC_ERROR}, mgr.Upsert(nullptr, write));
    EXPECT_FALSE(mgr.EnsureKeyInCache(nullptr, {895}));
}

TEST_F(MetaStorageBackendManagerTest, TestGcFillNeverOverwritesExistingHotKey) {
    for (const bool memory_primary : {false, true}) {
        SCOPED_TRACE(memory_primary);
        MetaStorageBackendManager mgr;
        auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
        auto *backup = persistent.get();
        InitRecoveringPair(mgr, std::move(persistent), memory_primary);
        auto old = MakeBatch({896});
        old.batch_locations[0]["sibling"] = MakeLocation("sibling", "sibling_uri");
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  backup->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->DeleteLocationsForMaintenance(nullptr, {896}, {{"loc_896"}}));
        EXPECT_TRUE(mgr.deleted_keys_.empty()); // partial deletion has no whole-key marker
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.EnsureCacheForGc(nullptr, {896}));
        CacheLocationMapVector maps;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->GetLocations(nullptr, {896}, maps));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("sibling"));

        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backup->MetaLocalBackend::Delete(nullptr, {896}));
        mgr.deleted_keys_.insert(896);
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.EnsureCacheForGc(nullptr, {896}));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->GetLocations(nullptr, {896}, maps));
        EXPECT_EQ(1u, maps[0].count("sibling")); // persistent NOENT cannot remove hot

        // Completing recovery does not make queued Redis contents authoritative.
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        mgr.deleted_keys_.clear();
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.EnsureCacheForGc(nullptr, {896}));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  backup->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.EnsureCacheForGc(nullptr, {896}));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->GetLocations(nullptr, {896}, maps));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("sibling"));
        EXPECT_TRUE(backup->full_get_keys.empty());
        EXPECT_EQ(0, backup->sync_calls);
    }
}

TEST_F(MetaStorageBackendManagerTest, TestGcFillsOnlyUnmarkedMissingKeysDuringRecover) {
    for (const bool memory_primary : {false, true}) {
        SCOPED_TRACE(memory_primary);
        MetaStorageBackendManager mgr;
        auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
        auto *backup = persistent.get();
        InitRecoveringPair(mgr, std::move(persistent), memory_primary);
        auto seed = MakeBatch({901, 902, 903});
        seed.batch_locations[2]["sibling"] = MakeLocation("sibling", "sibling_uri");
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
                  backup->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
        // An empty hot key still exists and must not regain its old Location.
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->Put(nullptr, {901}, {{}}, {{{"new", "value"}}}));
        mgr.deleted_keys_.insert(902);
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), mgr.EnsureCacheForGc(nullptr, {901, 902, 903}));
        EXPECT_EQ((std::vector<KeyTypeVec>{{903}}), backup->full_get_keys);
        CacheLocationMapVector maps;
        PropertyMapVector properties;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}),
                  mgr.cache_backend_->Get(nullptr, {901, 902, 903}, maps, properties));
        EXPECT_TRUE(maps[0].empty());
        EXPECT_EQ("value", properties[0].at("new"));
        EXPECT_TRUE(maps[1].empty());
        EXPECT_EQ(2u, maps[2].size());
        EXPECT_EQ("p0_903", properties[2].at("p0"));
        EXPECT_EQ(0, backup->sync_calls);

        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        mgr.deleted_keys_.clear();
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->Delete(nullptr, {903}));
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.EnsureCacheForGc(nullptr, {902, 903}));
        EXPECT_EQ((std::vector<KeyTypeVec>{{903}}), backup->full_get_keys);
        LocationsPerKey values;
        EXPECT_EQ((std::vector<std::vector<ErrorCode>>{{EC_NOENT}, {EC_NOENT}}),
                  mgr.GetLocationsForMaintenance(nullptr, {902, 903}, {{"loc_902"}, {"loc_903"}}, values));
    }
}

TEST_F(MetaStorageBackendManagerTest, TestGcFillFailureDoesNotBlockOtherKeys) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<PartialFillFailureBackend>();
    auto *backup = persistent.get();
    backup->failed_key = 905;
    InitRecoveringPair(mgr, std::move(persistent), false);
    auto seed = MakeBatch({904, 905, 906});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              backup->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              mgr.cache_backend_->Put(nullptr, {904}, {seed.batch_locations[0]}, {seed.batch_properties[0]}));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_TIMEOUT, EC_OK}), mgr.EnsureCacheForGc(nullptr, {904, 905, 906}));
    EXPECT_EQ((std::vector<KeyTypeVec>{{905, 906}}), backup->full_get_keys);
    CacheLocationMapVector maps;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK}),
              mgr.cache_backend_->GetLocations(nullptr, {904, 905, 906}, maps));
    EXPECT_EQ(1u, maps[0].count("loc_904"));
    EXPECT_EQ(1u, maps[2].count("loc_906"));
}

TEST_F(MetaStorageBackendManagerTest, TestGcFillRechecksRunningAfterTombstoneClear) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
    auto *backup = persistent.get();
    auto hot = std::make_unique<FinishRecoveryDuringExistsLocal>();
    hot->finish_recovery = [&mgr] {
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        std::unique_lock<std::shared_mutex> lock(mgr.deleted_keys_mutex_);
        mgr.deleted_keys_.clear();
    };
    InitRecoveringPair(mgr, std::move(persistent), false, std::move(hot));
    auto old = MakeBatch({907});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              backup->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
    mgr.deleted_keys_.insert(907);
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.EnsureCacheForGc(nullptr, {907}));
    EXPECT_TRUE(mgr.deleted_keys_.empty());
    EXPECT_TRUE(backup->full_get_keys.empty());
    CacheLocationMapVector maps;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, mgr.cache_backend_->GetLocations(nullptr, {907}, maps));
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceDeleteConvergesHotCopyAfterPersistentNoent) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_maintenance_persistent_noent";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_maintenance_persistent_noent", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    auto batch = MakeBatch({890});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.persistent_backend_->Delete(nullptr, {890}));

    int32_t reclaimed_count = 0;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.DeleteLocationsForMaintenance(
                  request_context_.get(), {890}, {{"loc_890"}}, reclaimed_count, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(1, reclaimed_count);

    CacheLocationMapVector hot_locations;
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT}), mgr.cache_backend_->GetLocations(nullptr, {890}, hot_locations));
    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceReadUsesHotWithoutRedisFallbackOrSync) {
    for (const bool memory_primary : {false, true}) {
        for (const bool recovering : {false, true}) {
            SCOPED_TRACE(memory_primary);
            SCOPED_TRACE(recovering);
            MetaStorageBackendManager mgr;
            auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
            auto *backup = persistent.get();
            InitRecoveringPair(mgr, std::move(persistent), memory_primary);
            if (!recovering) {
                mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
            }
            auto old = MakeBatch({1000, 1001});
            old.batch_locations[0]["removed"] = MakeLocation("removed", "removed_uri");
            ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
                      backup->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
            auto current = MakeBatch({1000});
            current.batch_locations[0]["loc_1000"] = MakeLocation("loc_1000", "updated_uri");
            ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                      mgr.cache_backend_->Put(
                          nullptr, current.batch_keys, current.batch_locations, current.batch_properties));

            LocationsPerKey values;
            EXPECT_EQ(
                (std::vector<std::vector<ErrorCode>>{{EC_OK, EC_NOENT}, {EC_NOENT}}),
                mgr.GetLocationsForMaintenance(nullptr, {1000, 1001}, {{"loc_1000", "removed"}, {"loc_1001"}}, values));
            ASSERT_TRUE(values[0][0]);
            EXPECT_EQ(current.batch_locations[0].at("loc_1000")->ToJsonString(), values[0][0]->ToJsonString());
            EXPECT_FALSE(values[0][1]);
            EXPECT_FALSE(values[1][0]);
            EXPECT_TRUE(mgr.SyncBeforeMaintenanceRead({1000, 1001}));
            EXPECT_EQ(0, backup->sync_calls);
            EXPECT_EQ(0, backup->target_get_calls);
            EXPECT_TRUE(backup->full_get_keys.empty());
        }
    }
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceDeleteUsesHotSiblingsAndSkipsEmptyOrMissingTargets) {
    for (const bool memory_primary : {false, true}) {
        SCOPED_TRACE(memory_primary);
        MetaStorageBackendManager mgr;
        auto persistent = std::make_unique<DeferredRecoverPersistentBackend>();
        auto *backup = persistent.get();
        InitRecoveringPair(mgr, std::move(persistent), memory_primary);
        auto seed = MakeBatch({1001, 1002, 1003, 1004});
        seed.batch_locations[0]["sibling"] = MakeLocation("sibling", "sibling_uri");
        seed.batch_locations[1]["sibling"] = MakeLocation("sibling", "sibling_uri");
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK}),
                  backup->Put(nullptr, seed.batch_keys, seed.batch_locations, seed.batch_properties));
        auto hot = seed;
        // 1002 reflects an earlier accepted sibling removal, still invisible in Redis.
        hot.batch_locations[1].erase("sibling");
        hot.batch_locations[2].clear();
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK, EC_OK}),
                  mgr.cache_backend_->Put(nullptr, hot.batch_keys, hot.batch_locations, hot.batch_properties));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.cache_backend_->Delete(nullptr, {1004}));

        int32_t reclaimed = 0;
        EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT, EC_OUT_OF_LIMIT}),
                  mgr.DeleteLocationsForMaintenance(nullptr,
                                                    {1001, 1002, 1003, 1004},
                                                    {{"loc_1001"}, {"loc_1002"}, {"loc_1003"}, {"loc_1004"}},
                                                    reclaimed,
                                                    mgr.UseLocalPrimaryForMaintenance()));
        EXPECT_EQ(1, reclaimed);
        EXPECT_EQ(1u, mgr.deleted_keys_.count(1002));
        EXPECT_EQ(1u, mgr.deleted_keys_.size());
        EXPECT_EQ(0, backup->id_get_calls);
        EXPECT_EQ(0, backup->target_get_calls);
        EXPECT_TRUE(backup->full_get_keys.empty());
        CacheLocationMapVector maps;
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_OK, EC_NOENT}),
                  mgr.cache_backend_->GetLocations(nullptr, {1001, 1002, 1003, 1004}, maps));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("sibling"));
        EXPECT_TRUE(maps[2].empty());
        ASSERT_EQ(1u, backup->writes.size());
        EXPECT_EQ((KeyTypeVec{1002}), backup->writes[0].keys);
        backup->Drain();
        EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_OK}), backup->GetLocations(nullptr, {1002, 1004}, maps));
    }
}

TEST_F(MetaStorageBackendManagerTest, TestMaintenanceWholeKeyDeleteFailureRemainsRetryable) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_maintenance_whole_key_retry";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_maintenance_whole_key_retry", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    ASSERT_EQ(EC_OK, mgr.persistent_backend_->Close());
    auto failing_backend = std::make_unique<FailOnceWholeKeyDeleteBackend>();
    ASSERT_EQ(EC_OK, failing_backend->Init("inst_maintenance_whole_key_retry", MakeSingleConfig(path + "_failing")));
    ASSERT_EQ(EC_OK, failing_backend->Open());
    auto *failing_backend_ptr = failing_backend.get();
    mgr.persistent_backend_ = std::move(failing_backend);

    auto batch = MakeBatch({1003});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));
    failing_backend_ptr->FailNextDelete();

    int32_t reclaimed_count = 0;
    EXPECT_EQ(
        (std::vector<ErrorCode>{EC_ERROR}),
        mgr.DeleteLocationsForMaintenance(
            request_context_.get(), {1003}, {{"loc_1003"}}, reclaimed_count, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(0, reclaimed_count);
    CacheLocationMapVector hot_locations;
    CacheLocationMapVector persistent_locations;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->GetLocations(nullptr, {1003}, hot_locations));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.persistent_backend_->GetLocations(nullptr, {1003}, persistent_locations));
    EXPECT_EQ(1u, hot_locations[0].count("loc_1003"));
    EXPECT_EQ(1u, persistent_locations[0].count("loc_1003"));

    EXPECT_EQ(
        (std::vector<ErrorCode>{EC_OK}),
        mgr.DeleteLocationsForMaintenance(
            request_context_.get(), {1003}, {{"loc_1003"}}, reclaimed_count, mgr.UseLocalPrimaryForMaintenance()));
    EXPECT_EQ(1, reclaimed_count);
    std::vector<bool> exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->Exists(nullptr, {1003}, exists));
    EXPECT_EQ((std::vector<bool>{false}), exists);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.persistent_backend_->Exists(nullptr, {1003}, exists));
    EXPECT_EQ((std::vector<bool>{false}), exists);
    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- PutMetaData / GetMetaData always routed to persistent --------------------

TEST_F(MetaStorageBackendManagerTest, TestPutGetMetaData) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_metadata";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_meta", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    FieldMap input = {{"k1", "v1"}, {"k2", "v2"}};
    ASSERT_EQ(EC_OK, mgr.PutMetaData(input));
    FieldMap output;
    ASSERT_EQ(EC_OK, mgr.GetMetaData(output));
    ASSERT_EQ("v1", output["k1"]);
    ASSERT_EQ("v2", output["k2"]);

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Init: invalid URI types rejected ----------------------------------------

TEST_F(MetaStorageBackendManagerTest, TestInitInvalidBackendTypesRejected) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_invalid";
    std::filesystem::remove(path);
    // Unknown persistent_type -> factory returns nullptr -> EC_ERROR.
    {
        auto config = std::make_shared<MetaStorageBackendConfig>();
        config->SetStorageType(META_CACHED_BACKEND_TYPE_STR);
        config->SetStorageUri("file://" + path + "?persistent_type=bogus&cache_type=local");
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_ERROR, mgr.Init("inst_bad_persistent", config));
    }
    // Unknown cache_type -> EC_ERROR (persistent constructed, local fails).
    {
        auto config = std::make_shared<MetaStorageBackendConfig>();
        config->SetStorageType(META_CACHED_BACKEND_TYPE_STR);
        config->SetStorageUri("file://" + path + "?persistent_type=dummy&cache_type=bogus");
        MetaStorageBackendManager mgr;
        ASSERT_EQ(EC_ERROR, mgr.Init("inst_bad_cache", config));
    }
}

// --- Single-backend: end-to-end CRUD -----------------------------------------

TEST_F(MetaStorageBackendManagerTest, TestSingleBackendCrud) {
    // Single-backend mode has no local cache / recover; every op goes straight
    // to the persistent backend. Exercises Put -> Get -> GetLocations ->
    // Delete(location_ids) -> reclaim to cover the no-local branches inside
    // each API (esp. MaybeReclaimEmptyKeys falling back to persistent).
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_single_crud";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_single_crud", MakeSingleConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    ASSERT_EQ(MetaStorageBackendManager::RecoverState::kRunning, mgr.GetRecoverState());
    ASSERT_FALSE(mgr.cache_backend_);

    KeyVector keys = {1, 2};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Put(request_context_.get(), batch));

    PropertyMapVector field_maps;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.GetProperties(nullptr, keys, {"p0"}, field_maps));
    ASSERT_EQ("p0_1", field_maps[0].at("p0"));

    std::vector<bool> exists_vec;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Exists(nullptr, keys, exists_vec));
    ASSERT_EQ((std::vector<bool>{true, true}), exists_vec);

    CacheLocationMapVector out_locs;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.GetLocations(request_context_.get(), keys, out_locs));
    ASSERT_EQ("uri_1", out_locs[0].at("loc_1")->SpecUriString(0));

    // Delete location field -> reclaim path resolves emptiness via persistent.
    LocationIdsPerKey loc_ids = {{"loc_1"}, {"loc_2"}};
    int32_t reclaimed = 0;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Delete(nullptr, keys, loc_ids, reclaimed));
    ASSERT_EQ(2, reclaimed);

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Exists(nullptr, keys, exists_vec));
    ASSERT_EQ((std::vector<bool>{false, false}), exists_vec);

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Recover phase: reads fall back to persistent when local misses ----------

TEST_F(MetaStorageBackendManagerTest, TestRecoverReadFallbackToPersistent) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_recover_read";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_recover_read", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Key 1 dual-write via manager (present in both local + persistent).
    KeyVector seeded = {1};
    auto batch = MakeBatch(seeded);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    // Key 2 only in persistent: write via persistent_backend_ directly so
    // local never sees it, simulating a pre-restart key awaiting back-fill.
    // Must serialize locations into properties manually because we are
    // bypassing the manager's BuildEffectiveFieldMaps; otherwise the later
    // GetLocations fallback would observe no location fields and throw.
    KeyVector extra = {2};
    auto extra_batch = MakeBatch(extra);
    SerializeLocationsIntoProperties(extra_batch);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.persistent_backend_->Put(
                  nullptr, extra_batch.batch_keys, extra_batch.batch_locations, extra_batch.batch_properties));

    // Flip back to Recover to force the local-miss -> persistent-fallback path.
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover, std::memory_order_release);

    KeyVector keys = {1, 2, 3};
    PropertyMapVector fms;
    auto ecs = mgr.GetProperties(nullptr, keys, {"p0"}, fms);
    ASSERT_EQ(EC_OK, ecs[0]);
    ASSERT_EQ(EC_OK, ecs[1]);
    ASSERT_EQ("p0_1", fms[0].at("p0"));
    ASSERT_EQ("p0_2", fms[1].at("p0"));

    std::vector<bool> exists_vec;
    auto exists_ecs = mgr.Exists(nullptr, keys, exists_vec);
    ASSERT_EQ(EC_OK, exists_ecs[0]);
    ASSERT_EQ(EC_OK, exists_ecs[1]);
    ASSERT_EQ((std::vector<bool>{true, true, false}), exists_vec);

    CacheLocationMapVector locs;
    auto loc_ecs = mgr.GetLocations(request_context_.get(), KeyVector{1, 2}, locs);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), loc_ecs);
    ASSERT_EQ("uri_2", locs[1].at("loc_2")->SpecUriString(0));

    // Targeted GetLocations(keys, location_ids) also falls back on miss.
    LocationIdsPerKey ids = {{"loc_1"}, {"loc_2"}};
    LocationsPerKey per_key_locs;
    auto per_ecs = mgr.GetLocations(request_context_.get(), KeyVector{1, 2}, ids, per_key_locs);
    ASSERT_EQ(EC_OK, per_ecs[0][0]);
    ASSERT_EQ(EC_OK, per_ecs[1][0]);
    ASSERT_EQ("uri_2", per_key_locs[1][0]->SpecUriString(0));

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Recover phase: writes dual-write; Delete records tombstone --------------

TEST_F(MetaStorageBackendManagerTest, TestRecoverWriteDualWriteAndDeleteTombstone) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_recover_write";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_recover_write", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Force Recover so Upsert hits EnsureKeyInCache and Delete
    // inserts into deleted_keys_.
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover, std::memory_order_release);

    // Put in Recover -> dual-write; then Delete in Recover -> tombstone set.
    KeyVector keys = {42};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Delete(nullptr, keys));
    {
        std::shared_lock<std::shared_mutex> lock(mgr.deleted_keys_mutex_);
        ASSERT_EQ(1u, mgr.deleted_keys_.count(42));
    }

    // Simulate a late backfill racing after Delete: BackfillKeysToCache must
    // see the tombstone and refuse to reinsert the key into local.
    CacheLocationMapVector stale_locs(1);
    PropertyMapVector stale_props(1);
    stale_props[0]["p0"] = "stale";
    int64_t skipped_dirty_keys = 0;
    bool backfill_success = false;
    ASSERT_EQ(
        0,
        mgr.BackfillKeysToCache(keys, stale_locs, stale_props, {EC_OK}, 256, 33, skipped_dirty_keys, backfill_success));
    EXPECT_TRUE(backfill_success);
    EXPECT_EQ(0, skipped_dirty_keys);
    std::vector<bool> exists_vec;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.cache_backend_->Exists(nullptr, keys, exists_vec));
    ASSERT_FALSE(exists_vec[0]);

    // Upsert under Recover fills missing keys via EnsureKeyInCache
    // before the conditional write. Seed key 7 into persistent only and
    // verify the upsert is observable afterwards.
    KeyVector k7 = {7};
    auto batch7 = MakeBatch(k7);
    SerializeLocationsIntoProperties(batch7);
    ASSERT_EQ(
        (std::vector<ErrorCode>{EC_OK}),
        mgr.persistent_backend_->Put(nullptr, batch7.batch_keys, batch7.batch_locations, batch7.batch_properties));

    BatchMetaData upsert_batch;
    upsert_batch.batch_keys = k7;
    upsert_batch.batch_properties.resize(1);
    upsert_batch.batch_properties[0]["p0"] = "p0_7_updated";
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Upsert(request_context_.get(), upsert_batch));

    PropertyMapVector fms;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.GetProperties(nullptr, k7, {"p0"}, fms));
    ASSERT_EQ("p0_7_updated", fms[0].at("p0"));

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Running phase: reads stay local-only, no persistent fallback ------------

TEST_F(MetaStorageBackendManagerTest, TestRunningReadLocalOnly) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_running_read";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_running", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Dual-write key 1 (visible from both).
    KeyVector k1 = {1};
    auto b1 = MakeBatch(k1);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), b1));

    // Bypass manager and write key 2 directly into persistent so local does
    // not know about it; in Running state reads must not see it.
    KeyVector k2 = {2};
    auto b2 = MakeBatch(k2);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              mgr.persistent_backend_->Put(nullptr, b2.batch_keys, b2.batch_locations, b2.batch_properties));

    std::vector<bool> exists_vec;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Exists(nullptr, KeyVector{1, 2}, exists_vec));
    ASSERT_EQ((std::vector<bool>{true, false}), exists_vec);

    PropertyMapVector fms;
    auto ecs = mgr.GetProperties(nullptr, KeyVector{2}, {"p0"}, fms);
    // Local miss: EC_OK with empty map OR EC_NOENT, both must not leak the
    // persistent-only entry.
    ASSERT_TRUE(ecs[0] == EC_NOENT || (ecs[0] == EC_OK && fms[0].empty()));

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- GetLocations(keys, location_ids): per-field EC semantics ----------------

TEST_F(MetaStorageBackendManagerTest, TestGetLocationsPerLocationIdSemantics) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_get_loc_ids";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_get_loc_ids", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Two keys, each with one real location. Request two ids per key: one
    // existing, one non-existent -> per-id EC must be {EC_OK, EC_NOENT}.
    KeyVector keys = {5, 6};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), mgr.Put(request_context_.get(), batch));

    LocationIdsPerKey ids = {{"loc_5", "missing_loc"}, {"loc_6", "missing_loc"}};
    LocationsPerKey out_locs;
    auto ecs = mgr.GetLocations(request_context_.get(), keys, ids, out_locs);
    ASSERT_EQ(2u, ecs.size());
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}), ecs[0]);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}), ecs[1]);
    ASSERT_EQ("uri_5", out_locs[0][0]->SpecUriString(0));
    ASSERT_EQ("uri_6", out_locs[1][0]->SpecUriString(0));

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Empty inputs on key-level APIs ------------------------------------------

TEST_F(MetaStorageBackendManagerTest, TestEmptyInputsAreNoOp) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_empty";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_empty", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    int32_t reclaimed = -1;
    auto del_ecs = mgr.Delete(nullptr, /*keys*/ {}, /*location_ids*/ {}, reclaimed);
    ASSERT_TRUE(del_ecs.empty());
    ASSERT_EQ(0, reclaimed);

    BatchMetaData empty_batch;
    auto put_ecs = mgr.Put(request_context_.get(), empty_batch);
    ASSERT_TRUE(put_ecs.empty());

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Tombstone: GetLocationIds ignores empty-value fields --------------------

TEST_F(MetaStorageBackendManagerTest, TestGetLocationIdsIgnoresTombstone) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_tombstone";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_tomb", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Put key 10 with a real location.
    KeyVector keys = {10};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    // Verify GetLocationIds returns the real location.
    LocationIdsPerKey loc_ids;
    auto ecs = mgr.GetLocationIds(nullptr, keys, loc_ids);
    ASSERT_EQ(EC_OK, ecs[0]);
    ASSERT_EQ(1u, loc_ids[0].size());
    EXPECT_EQ("loc_10", loc_ids[0][0]);

    // Now delete the location via DeleteLocations on both backends directly.
    LocationIdsPerKey del_loc_ids = {{"loc_10"}};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.persistent_backend_->DeleteLocations(nullptr, keys, del_loc_ids));
    if (mgr.cache_backend_) {
        mgr.cache_backend_->DeleteLocations(nullptr, keys, del_loc_ids);
    }

    // GetLocationIds should now return EC_OK with empty location ids
    // (key still exists but has no valid non-tombstone locations).
    loc_ids.clear();
    ecs = mgr.GetLocationIds(nullptr, keys, loc_ids);
    ASSERT_EQ(EC_OK, ecs[0]);
    EXPECT_TRUE(loc_ids[0].empty());

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Delete with empty location_ids per key is a no-op -----------------------

TEST_F(MetaStorageBackendManagerTest, TestDeleteEmptyLocationIdsIsNoOp) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_del_empty_lids";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_del_empty", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Put key 20 with a real location.
    KeyVector keys = {20};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    // Delete with empty location_ids should be a no-op → EC_OK, 0 reclaimed.
    int32_t reclaimed = -1;
    LocationIdsPerKey empty_ids = {{}};
    auto del_ecs = mgr.Delete(nullptr, keys, empty_ids, reclaimed);
    ASSERT_EQ(EC_OK, del_ecs[0]);
    ASSERT_EQ(0, reclaimed);

    // The original location should still exist.
    LocationIdsPerKey loc_ids;
    auto get_ecs = mgr.GetLocationIds(nullptr, keys, loc_ids);
    ASSERT_EQ(EC_OK, get_ecs[0]);
    ASSERT_EQ(1u, loc_ids[0].size());
    EXPECT_EQ("loc_20", loc_ids[0][0]);

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- MaybeReclaimEmptyKeys after deleting last location ----------------------

TEST_F(MetaStorageBackendManagerTest, TestMaybeReclaimEmptyKeysAfterLastLocationDeleted) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_reclaim_empty";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_reclaim", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Put key 30 with a single location.
    KeyVector keys = {30};
    auto batch = MakeBatch(keys);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    // Delete that location → the key should be auto-reclaimed.
    int32_t reclaimed = 0;
    LocationIdsPerKey ids = {{"loc_30"}};
    auto del_ecs = mgr.Delete(nullptr, keys, ids, reclaimed);
    ASSERT_EQ(EC_OK, del_ecs[0]);
    EXPECT_EQ(1, reclaimed);

    // The key should no longer exist.
    std::vector<bool> exists_vec;
    auto exists_ecs = mgr.Exists(nullptr, keys, exists_vec);
    ASSERT_EQ(EC_OK, exists_ecs[0]);
    EXPECT_FALSE(exists_vec[0]);

    ASSERT_EQ(EC_OK, mgr.Close());
}

TEST_F(MetaStorageBackendManagerTest, TestMaybeReclaimCountsDuplicateKeyOnce) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_reclaim_duplicate_key";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_reclaim_duplicate", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    constexpr KeyType key = 31;
    BatchMetaData batch;
    batch.batch_keys = {key};
    batch.batch_indexs = {0};
    batch.batch_locations.resize(1);
    batch.batch_properties.resize(1);
    batch.batch_locations[0].emplace("loc_31_a", MakeLocation("loc_31_a", "uri_31_a"));
    batch.batch_locations[0].emplace("loc_31_b", MakeLocation("loc_31_b", "uri_31_b"));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), mgr.Put(request_context_.get(), batch));

    // MetaSearcher flattens one location-deletion task per entry, so deleting
    // the final two locations of one block legitimately supplies the key twice.
    // The physical key and key-count metadata must nevertheless be reclaimed
    // exactly once.
    const KeyVector duplicate_keys = {key, key};
    const LocationIdsPerKey location_ids = {{"loc_31_a"}, {"loc_31_b"}};
    int32_t reclaimed = 0;
    const auto delete_ecs = mgr.Delete(nullptr, duplicate_keys, location_ids, reclaimed);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), delete_ecs);
    EXPECT_EQ(1, reclaimed);

    std::vector<bool> exists;
    const auto exists_ecs = mgr.Exists(nullptr, {key}, exists);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), exists_ecs);
    ASSERT_EQ(1u, exists.size());
    EXPECT_FALSE(exists[0]);

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Multi-key, multi-location: gradual deletion until key reclaimed ----------

TEST_F(MetaStorageBackendManagerTest, TestMultiKeyMultiLocationGradualDeletion) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_multi_loc_gradual";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_multi_loc", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // Put 3 keys, each with 3 locations in a single batch (Put is overwrite,
    // so all locations must be in the same batch).
    KeyVector keys = {40, 50, 60};
    BatchMetaData batch;
    batch.batch_keys = keys;
    batch.batch_indexs = {0, 1, 2};
    batch.batch_locations.resize(keys.size());
    batch.batch_properties.resize(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
        const std::string key_str = std::to_string(keys[i]);
        const std::string loc_a = "loc_" + key_str;
        const std::string loc_b = "loc_" + key_str + "_b";
        const std::string loc_c = "loc_" + key_str + "_c";
        batch.batch_locations[i].emplace(loc_a, MakeLocation(loc_a, "uri_a_" + key_str));
        batch.batch_locations[i].emplace(loc_b, MakeLocation(loc_b, "uri_b_" + key_str));
        batch.batch_locations[i].emplace(loc_c, MakeLocation(loc_c, "uri_c_" + key_str));
        batch.batch_properties[i]["p0"] = "p0_" + key_str;
    }
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), mgr.Put(request_context_.get(), batch));

    // Verify each key now has 3 locations.
    {
        CacheLocationMapVector out_locations;
        auto get_ecs = mgr.GetLocations(request_context_.get(), keys, out_locations);
        for (size_t i = 0; i < keys.size(); ++i) {
            ASSERT_EQ(EC_OK, get_ecs[i]) << "key=" << keys[i];
            ASSERT_EQ(3u, out_locations[i].size()) << "key=" << keys[i] << " should have 3 locations";
        }
    }

    // --- Round 1: delete 1 location from each key → keys still alive ---------
    {
        LocationIdsPerKey del_ids = {
            {"loc_40"},
            {"loc_50"},
            {"loc_60"},
        };
        int32_t reclaimed = -1;
        auto del_ecs = mgr.Delete(nullptr, keys, del_ids, reclaimed);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), del_ecs);
        EXPECT_EQ(0, reclaimed) << "keys still have 2 locations each, none should be reclaimed";

        // All keys should still exist.
        std::vector<bool> exists_vec;
        auto exists_ecs = mgr.Exists(nullptr, keys, exists_vec);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), exists_ecs);
        ASSERT_EQ((std::vector<bool>{true, true, true}), exists_vec);

        // Each key should have exactly 2 remaining locations.
        CacheLocationMapVector out_locations;
        auto get_ecs = mgr.GetLocations(request_context_.get(), keys, out_locations);
        for (size_t i = 0; i < keys.size(); ++i) {
            ASSERT_EQ(EC_OK, get_ecs[i]);
            EXPECT_EQ(2u, out_locations[i].size()) << "key=" << keys[i] << " should have 2 locations left";
        }
    }

    // --- Round 2: delete another location from each key → keys still alive ---
    {
        LocationIdsPerKey del_ids = {
            {"loc_40_b"},
            {"loc_50_b"},
            {"loc_60_b"},
        };
        int32_t reclaimed = -1;
        auto del_ecs = mgr.Delete(nullptr, keys, del_ids, reclaimed);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), del_ecs);
        EXPECT_EQ(0, reclaimed) << "keys still have 1 location each, none should be reclaimed";

        // All keys should still exist.
        std::vector<bool> exists_vec;
        auto exists_ecs = mgr.Exists(nullptr, keys, exists_vec);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), exists_ecs);
        ASSERT_EQ((std::vector<bool>{true, true, true}), exists_vec);

        // Each key should have exactly 1 remaining location.
        CacheLocationMapVector out_locations;
        auto get_ecs = mgr.GetLocations(request_context_.get(), keys, out_locations);
        for (size_t i = 0; i < keys.size(); ++i) {
            ASSERT_EQ(EC_OK, get_ecs[i]);
            EXPECT_EQ(1u, out_locations[i].size()) << "key=" << keys[i] << " should have 1 location left";
            // Verify the remaining location is the "_c" one.
            const std::string expected_id = "loc_" + std::to_string(keys[i]) + "_c";
            EXPECT_TRUE(out_locations[i].count(expected_id) > 0) << "remaining location should be " << expected_id;
        }
    }

    // --- Round 3: delete the last location → all keys should be reclaimed ----
    {
        LocationIdsPerKey del_ids = {
            {"loc_40_c"},
            {"loc_50_c"},
            {"loc_60_c"},
        };
        int32_t reclaimed = -1;
        auto del_ecs = mgr.Delete(nullptr, keys, del_ids, reclaimed);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), del_ecs);
        EXPECT_EQ(3, reclaimed) << "all 3 keys should be reclaimed after last location deleted";

        // All keys should be gone.
        std::vector<bool> exists_vec;
        auto exists_ecs = mgr.Exists(nullptr, keys, exists_vec);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), exists_ecs);
        ASSERT_EQ((std::vector<bool>{false, false, false}), exists_vec);
    }

    ASSERT_EQ(EC_OK, mgr.Close());
}

// --- Mixed scenario: some keys reclaimed, some survive -----------------------

TEST_F(MetaStorageBackendManagerTest, TestMultiKeyPartialReclamation) {
    const std::string path = GetPrivateTestRuntimeDataPath() + "mgr_partial_reclaim";
    std::filesystem::remove(path);
    MetaStorageBackendManager mgr;
    ASSERT_EQ(EC_OK, mgr.Init("inst_partial", MakeDualConfig(path)));
    ASSERT_EQ(EC_OK, mgr.Open());
    WaitRunning(mgr);

    // key 70: 2 locations (loc_70, loc_70_b)
    // key 80: 3 locations (loc_80, loc_80_b, loc_80_c)
    // key 90: 1 location  (loc_90)
    // All locations must be in a single Put per key (Put is overwrite).
    KeyVector keys = {70, 80, 90};
    BatchMetaData batch;
    batch.batch_keys = keys;
    batch.batch_indexs = {0, 1, 2};
    batch.batch_locations.resize(3);
    batch.batch_properties.resize(3);
    // key 70: 2 locations
    batch.batch_locations[0].emplace("loc_70", MakeLocation("loc_70", "uri_70"));
    batch.batch_locations[0].emplace("loc_70_b", MakeLocation("loc_70_b", "uri_70_b"));
    batch.batch_properties[0]["p0"] = "p0_70";
    // key 80: 3 locations
    batch.batch_locations[1].emplace("loc_80", MakeLocation("loc_80", "uri_80"));
    batch.batch_locations[1].emplace("loc_80_b", MakeLocation("loc_80_b", "uri_80_b"));
    batch.batch_locations[1].emplace("loc_80_c", MakeLocation("loc_80_c", "uri_80_c"));
    batch.batch_properties[1]["p0"] = "p0_80";
    // key 90: 1 location
    batch.batch_locations[2].emplace("loc_90", MakeLocation("loc_90", "uri_90"));
    batch.batch_properties[2]["p0"] = "p0_90";
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), mgr.Put(request_context_.get(), batch));

    // Verify initial state: key70=2, key80=3, key90=1
    {
        CacheLocationMapVector out_locations;
        auto get_ecs = mgr.GetLocations(request_context_.get(), keys, out_locations);
        ASSERT_EQ(EC_OK, get_ecs[0]);
        ASSERT_EQ(EC_OK, get_ecs[1]);
        ASSERT_EQ(EC_OK, get_ecs[2]);
        EXPECT_EQ(2u, out_locations[0].size());
        EXPECT_EQ(3u, out_locations[1].size());
        EXPECT_EQ(1u, out_locations[2].size());
    }

    // Delete: key70 loses 1 of 2, key80 loses all 3, key90 loses its only 1.
    // Expected: key70 survives, key80 and key90 are reclaimed.
    {
        LocationIdsPerKey del_ids = {
            {"loc_70"},                         // key70: 1 of 2 deleted → survives
            {"loc_80", "loc_80_b", "loc_80_c"}, // key80: all 3 deleted → reclaimed
            {"loc_90"},                         // key90: only 1 deleted → reclaimed
        };
        int32_t reclaimed = -1;
        auto del_ecs = mgr.Delete(nullptr, keys, del_ids, reclaimed);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), del_ecs);
        EXPECT_EQ(2, reclaimed) << "key80 and key90 should be reclaimed";
    }

    // Verify: key70 still exists with 1 location, key80 and key90 are gone.
    {
        std::vector<bool> exists_vec;
        auto exists_ecs = mgr.Exists(nullptr, keys, exists_vec);
        ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}), exists_ecs);
        EXPECT_TRUE(exists_vec[0]) << "key70 should still exist";
        EXPECT_FALSE(exists_vec[1]) << "key80 should be reclaimed";
        EXPECT_FALSE(exists_vec[2]) << "key90 should be reclaimed";
    }

    // key70 should have exactly 1 remaining location.
    {
        CacheLocationMapVector out_locations;
        auto get_ecs = mgr.GetLocations(request_context_.get(), {70}, out_locations);
        ASSERT_EQ(EC_OK, get_ecs[0]);
        ASSERT_EQ(1u, out_locations[0].size());
        EXPECT_TRUE(out_locations[0].count("loc_70_b") > 0);
    }

    ASSERT_EQ(EC_OK, mgr.Close());
}

} // namespace kv_cache_manager
