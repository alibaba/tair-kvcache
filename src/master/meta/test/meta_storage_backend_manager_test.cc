#include <algorithm>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/master/common/request_context.h"
#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/cache_location.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_async_redis_backend.h"
#include "src/master/meta/meta_dummy_backend.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_redis_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/meta/simple/simple_kv_cache_backend.h"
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
    explicit PausedRecoverBackend(std::shared_future<void> resume) : resume_(std::move(resume)) {}

    std::vector<ErrorCode> Get(RequestContext *ctx,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &locations,
                               PropertyMapVector &properties) noexcept override {
        auto results = MetaLocalBackend::Get(ctx, keys, locations, properties);
        if (pause_next_get_.exchange(false)) {
            snapshot_ready.set_value();
            resume_.wait();
        }
        return results;
    }

    std::promise<void> snapshot_ready;

private:
    std::atomic<bool> pause_next_get_{true};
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
        ++list_calls_;
        if (list_calls_ <= scan_failures_) {
            return EC_ERROR;
        }
        out_next_cursor = SCAN_BASE_CURSOR;
        out_keys = {101};
        return EC_OK;
    }

    std::vector<ErrorCode> Get(RequestContext *,
                               const KeyTypeVec &keys,
                               CacheLocationMapVector &out_locations,
                               PropertyMapVector &out_properties) noexcept override {
        ++get_calls_;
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
    int scan_failures_ = 0;
    int get_failures_ = 0;
    bool malformed_get_ = false;
    int list_calls_ = 0;
    int get_calls_ = 0;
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

    // Spin until recover finishes (dual-backend only). The background thread
    // scans the (tiny) persistent store and flips to kRunning; a 1 s budget is
    // plenty under the dummy backend and keeps the test snappy.
    static void WaitRunning(MetaStorageBackendManager &mgr) {
        for (int i = 0; i < 100; ++i) {
            if (mgr.GetRecoverState() == MetaStorageBackendManager::RecoverState::kRunning) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        FAIL() << "recover did not finish in time";
    }

protected:
    void InitRecoveringPair(MetaStorageBackendManager &mgr,
                            std::unique_ptr<MetaLocalBackend> persistent,
                            bool memory_primary,
                            std::unique_ptr<MetaLocalBackend> local = std::make_unique<MetaLocalBackend>()) {
        auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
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
        ASSERT_TRUE(mgr.recover_thread_.joinable());
        mgr.recover_thread_.join();
        EXPECT_EQ(failures == 0, mgr.GetRecoverState() == MetaStorageBackendManager::RecoverState::kRunning);
    }
}

TEST_F(MetaStorageBackendManagerTest, TestMemoryPrimaryRecoverUsesPersistentFirstAndKeepsBaseFallback) {
    MetaStorageBackendManager mgr;
    // Destruction also releases the waiter if an assertion exits early.
    std::promise<void> resume;
    InitMemoryPrimary(mgr);
    auto persistent = std::make_unique<PausedRecoverBackend>(resume.get_future().share());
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
    mgr.recover_thread_.join();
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
    EXPECT_TRUE(mgr.is_closed_.load(std::memory_order_acquire));
    EXPECT_EQ(1, persistent_calls->open_calls);
    EXPECT_EQ(1, cache_calls->open_calls);
    EXPECT_EQ(1, persistent_calls->close_calls);
    EXPECT_EQ(1, cache_calls->close_calls);
    EXPECT_FALSE(mgr.recover_thread_.joinable());
}

TEST_F(MetaStorageBackendManagerTest, TestPersistentOpenFailureRollsBackBackend) {
    auto persistent_calls = std::make_shared<BackendLifecycleCalls>();
    persistent_calls->open_result = EC_ERROR;

    MetaStorageBackendManager mgr;
    mgr.instance_id_ = "persistent_rollback_instance";
    mgr.persistent_backend_ = std::make_unique<LifecycleMetaLocalBackend>(persistent_calls);

    EXPECT_EQ(EC_ERROR, mgr.Open());
    EXPECT_TRUE(mgr.is_closed_.load(std::memory_order_acquire));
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
    EXPECT_EQ(0, malformed_put.BackfillKeysToCache(keys, locations, properties, {EC_OK, EC_OK}, &backfill_success));
    EXPECT_FALSE(backfill_success);
    backfill_success = true;
    EXPECT_EQ(
        0,
        malformed_put.BackfillKeysToCache(
            keys, CacheLocationMapVector(1), properties, std::vector<ErrorCode>{EC_OK, EC_OK}, &backfill_success));
    EXPECT_FALSE(backfill_success);
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverFailureKeepsFallbackAndTombstones) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<ScriptedRecoverPersistentBackend>(/*scan_failures*/ 3,
                                                                         /*get_failures*/ 0,
                                                                         /*malformed_get*/ false);
    auto *persistent_ptr = persistent.get();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    mgr.deleted_keys_.insert(404);

    mgr.AsyncRecoverTask();

    EXPECT_EQ(3, persistent_ptr->list_calls());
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

    mgr.AsyncRecoverTask();

    EXPECT_EQ(3, persistent_ptr->get_calls());
    EXPECT_EQ(MetaStorageBackendManager::RecoverState::kRecover, mgr.GetRecoverState());
}

TEST_F(MetaStorageBackendManagerTest, TestRecoverRetriesSameBatchUntilFullyBackfilled) {
    MetaStorageBackendManager mgr;
    auto persistent = std::make_unique<ScriptedRecoverPersistentBackend>(/*scan_failures*/ 0,
                                                                         /*get_failures*/ 1,
                                                                         /*malformed_get*/ false);
    auto *persistent_ptr = persistent.get();
    auto cache = std::make_unique<FlakyRecoverCacheBackend>(/*put_failures*/ 1);
    auto *cache_ptr = cache.get();
    mgr.persistent_backend_ = std::move(persistent);
    mgr.cache_backend_ = std::move(cache);
    mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    mgr.deleted_keys_.insert(404);

    mgr.AsyncRecoverTask();

    // First Get fails, then the first cache fill fails. Neither attempt may
    // rescan or advance the cursor; only the third complete attempt publishes
    // the retained batch and clears Recover-time tombstones.
    EXPECT_EQ(1, persistent_ptr->list_calls());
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

    for (bool enabled : {true, false}) {
        ScopedEnv env("KVCM_RECOVER_ARENA_ROTATION_ENABLED", enabled ? "true" : "false");
        MetaStorageBackendManager mgr;
        auto backend = std::make_unique<RecordingBackend>(ctl);
        auto *record = backend.get();
        mgr.persistent_backend_ = std::move(backend);
        mgr.cache_backend_ = std::make_unique<RecoverContractCacheBackend>();
        mgr.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
        mgr.AsyncRecoverTask();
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

TEST_F(MetaStorageBackendManagerTest, ReadViewsPreserveRecoveryFallbackAndDeletedKeyFiltering) {
    MetaStorageBackendManager manager;
    auto config = std::make_shared<MetaStorageBackendConfig>();
    config->SetStorageUri("local://?capacity=1&num_shard_bits=0");
    manager.persistent_backend_ = std::make_unique<MetaLocalBackend>();
    manager.cache_backend_ = std::make_unique<SimpleKVCacheBackend>(std::make_shared<const std::string>("spec"));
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
    CompactLocationsPerKey locations(true);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_NOENT, EC_NOENT}),
              manager.GetLocationValuesCompact(nullptr, keys, 4, locations));
    ASSERT_TRUE(locations.IsValid(4));
    EXPECT_EQ(2u, locations.values.size());
    EXPECT_EQ(new_uri, (*locations.ReadViews(0).begin()).SpecUri(0));
    EXPECT_EQ(old_uri, (*locations.ReadViews(1).begin()).SpecUri(0));
    EXPECT_TRUE(locations.ReadViews(2).empty());
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT, EC_NOENT, EC_NOENT}),
              manager.GetLocationValuesCompact(nullptr, keys, 4, locations));
    ASSERT_TRUE(locations.IsValid(4));
    EXPECT_TRUE(locations.values.empty());
    EXPECT_EQ(new_uri, (*locations.ReadViews(0).begin()).SpecUri(0));
    EXPECT_TRUE(locations.ReadViews(1).empty());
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
    EXPECT_EQ("cache_current", locations[0][1]->location_specs().front().uri());
    ASSERT_EQ(1u, locations[1].size());
    ASSERT_TRUE(locations[1][0]);
    EXPECT_EQ("persistent_fallback", locations[1][0]->location_specs().front().uri());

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
    EXPECT_EQ("cache_current", locations[0][1]->location_specs().front().uri());
    ASSERT_TRUE(locations[1][0]);
    EXPECT_EQ("persistent_fallback", locations[1][0]->location_specs().front().uri());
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
        ASSERT_EQ("uri_" + std::to_string(keys[i]), it->second->location_specs().front().uri());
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
        auto persistent = std::make_unique<PausedRecoverBackend>(resume.get_future().share());
        auto ready = persistent->snapshot_ready.get_future();
        InitRecoveringPair(mgr, std::move(persistent), memory_primary);
        const auto old = MakeBatch({889});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.persistent_backend_->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.cache_backend_->Put(nullptr, old.batch_keys, old.batch_locations, old.batch_properties));
        mgr.recover_thread_ = std::thread([&mgr] { mgr.AsyncRecoverTask(); });
        ASSERT_EQ(std::future_status::ready, ready.wait_for(std::chrono::seconds(2)));

        int32_t reclaimed_count = 0;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  mgr.DeleteLocationsForMaintenance(
                      nullptr, {889}, {{"loc_889"}}, reclaimed_count, mgr.UseLocalPrimaryForMaintenance()));
        EXPECT_EQ(1, reclaimed_count);
        EXPECT_EQ(1u, mgr.deleted_keys_.count(889));
        resume.set_value();
        mgr.recover_thread_.join();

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
        EXPECT_EQ(0, mgr.BackfillKeysToCache(old.batch_keys, old.batch_locations, old.batch_properties, {EC_OK}));
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, mgr.EnsureCacheForGc(nullptr, {889}));

        backup->Drain();
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, backup->MetaLocalBackend::GetLocations(nullptr, {889}, maps));
        EXPECT_EQ(1u, maps[0].size());
        EXPECT_EQ(1u, maps[0].count("new_location"));
        mgr.AsyncRecoverTask();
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
        ASSERT_EQ(2,
                  mgr.BackfillKeysToCache({892, 893},
                                          {seed.batch_locations[1], seed.batch_locations[2]},
                                          {seed.batch_properties[1], seed.batch_properties[2]},
                                          {EC_OK, EC_OK}));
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
        EXPECT_EQ(0, mgr.BackfillKeysToCache({892}, {seed.batch_locations[1]}, {seed.batch_properties[1]}, {EC_OK}));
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
        std::lock_guard<std::mutex> lock(mgr.deleted_keys_mutex_);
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
    ASSERT_EQ("uri_1", out_locs[0].at("loc_1")->location_specs().front().uri());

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
    ASSERT_EQ("uri_2", locs[1].at("loc_2")->location_specs().front().uri());

    // Targeted GetLocations(keys, location_ids) also falls back on miss.
    LocationIdsPerKey ids = {{"loc_1"}, {"loc_2"}};
    LocationsPerKey per_key_locs;
    auto per_ecs = mgr.GetLocations(request_context_.get(), KeyVector{1, 2}, ids, per_key_locs);
    ASSERT_EQ(EC_OK, per_ecs[0][0]);
    ASSERT_EQ(EC_OK, per_ecs[1][0]);
    ASSERT_EQ("uri_2", per_key_locs[1][0]->location_specs().front().uri());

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
        std::lock_guard<std::mutex> lock(mgr.deleted_keys_mutex_);
        ASSERT_EQ(1u, mgr.deleted_keys_.count(42));
    }

    // Simulate a late backfill racing after Delete: BackfillKeysToCache must
    // see the tombstone and refuse to reinsert the key into local.
    CacheLocationMapVector stale_locs(1);
    PropertyMapVector stale_props(1);
    stale_props[0]["p0"] = "stale";
    ASSERT_EQ(0, mgr.BackfillKeysToCache(keys, stale_locs, stale_props, {EC_OK}));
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
    ASSERT_EQ("uri_5", out_locs[0][0]->location_specs().front().uri());
    ASSERT_EQ("uri_6", out_locs[1][0]->location_specs().front().uri());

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

namespace {
class ReservedBackup final : public MetaLocalBackend {
public:
    ErrorCode health = EC_OK;
    ErrorCode reserve_error = EC_OK;
    ErrorCode publish_error = EC_OK;
    bool malformed_publish = false;
    bool ignore_local_failures = false;
    bool best_effort_on_full = false;
    bool durable = false;
    size_t reservations = 0, publications = 0, cancellations = 0, syncs = 0;
    size_t strict_reservations = 0, dropped_reservations = 0;
    MetaWriteKind last_kind = MetaWriteKind::kPut;
    KeyVector last_keys;
    LocationIdsPerKey last_ids;
    std::vector<ErrorCode> last_mask;
    std::function<void()> before_reserve, before_publish;

    ErrorCode GetHealth() const noexcept override { return health; }
    bool SupportsReservedWrite() const noexcept override { return true; }
    ErrorCode ReserveWrite(MetaWriteKind kind,
                           RequestContext *,
                           const KeyVector &keys,
                           const CacheLocationMapVector *,
                           const PropertyMapVector *,
                           const LocationIdsPerKey *ids,
                           std::unique_ptr<MetaWriteReservation> *out) noexcept override {
        return Reserve(kind, keys, ids, out, false);
    }
    ErrorCode ReserveStrictWrite(MetaWriteKind kind,
                                 RequestContext *,
                                 const KeyVector &keys,
                                 const CacheLocationMapVector *,
                                 const PropertyMapVector *,
                                 const LocationIdsPerKey *ids,
                                 std::unique_ptr<MetaWriteReservation> *out) noexcept override {
        ++strict_reservations;
        return Reserve(kind, keys, ids, out, true);
    }
    bool Sync(const KeyVector &) noexcept override {
        ++syncs;
        return durable && health == EC_OK;
    }
    bool SyncAll() noexcept override {
        ++syncs;
        return durable && health == EC_OK;
    }
    ErrorCode GetMetaData(FieldMap &out) noexcept override {
        out = {{"aux", "available"}};
        return health;
    }

private:
    ErrorCode Reserve(MetaWriteKind kind,
                      const KeyVector &keys,
                      const LocationIdsPerKey *ids,
                      std::unique_ptr<MetaWriteReservation> *out,
                      bool strict) noexcept {
        ++reservations;
        out->reset();
        if (reserve_error != EC_OK && (strict || !best_effort_on_full || reserve_error != EC_OUT_OF_LIMIT)) {
            return reserve_error;
        }
        if (reserve_error == EC_OUT_OF_LIMIT) {
            ++dropped_reservations;
        }
        last_kind = kind;
        last_keys = keys;
        last_ids = ids ? *ids : LocationIdsPerKey{};
        last_mask.resize(keys.size());
        if (before_reserve) {
            before_reserve();
        }
        *out = std::make_unique<Reservation>(*this, keys.size());
        return EC_OK;
    }
    class Reservation final : public MetaWriteReservation {
    public:
        Reservation(ReservedBackup &owner, size_t count) : owner_(owner), result_(count) {}
        ~Reservation() override {
            if (!published_) {
                ++owner_.cancellations;
            }
        }
        std::vector<ErrorCode> Publish(const std::vector<ErrorCode> &local) noexcept override {
            ++owner_.publications;
            published_ = true;
            if (owner_.before_publish) {
                owner_.before_publish();
            }
            if (local.size() != result_.size() || owner_.malformed_publish) {
                result_.clear();
                return std::move(result_);
            }
            for (size_t i = 0; i < local.size(); ++i) {
                owner_.last_mask[i] = local[i];
                const bool deleting =
                    owner_.last_kind == MetaWriteKind::kDelete || owner_.last_kind == MetaWriteKind::kDeleteLocations;
                const bool accepted = local[i] == EC_OK || (deleting && local[i] == EC_NOENT);
                result_[i] = accepted && owner_.publish_error != EC_OK ? owner_.publish_error : local[i];
                if (owner_.ignore_local_failures && local[i] != EC_OK) {
                    result_[i] = EC_OK;
                }
            }
            return std::move(result_);
        }

    private:
        ReservedBackup &owner_;
        std::vector<ErrorCode> result_;
        bool published_ = false;
    };
};

class ReservedRejectSecondLocal final : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Put(RequestContext *context,
                               const KeyVector &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties) noexcept override {
        if (keys.size() == 2) {
            auto result = MetaLocalBackend::Put(context, {keys[0]}, {locations[0]}, {properties[0]});
            result.push_back(EC_NOSPC);
            return result;
        }
        return MetaLocalBackend::Put(context, keys, locations, properties);
    }
};

class DeleteLocationsRecordingLocal final : public MetaLocalBackend {
public:
    size_t deletion_calls = 0;
    std::vector<ErrorCode>
    DeleteLocations(RequestContext *context, const KeyVector &keys, const LocationIdsPerKey &ids) noexcept override {
        ++deletion_calls;
        return MetaLocalBackend::DeleteLocations(context, keys, ids);
    }
};

ReservedBackup *InstallReservedBackup(MetaStorageBackendManager &manager,
                                      std::unique_ptr<MetaLocalBackend> local = std::make_unique<MetaLocalBackend>()) {
    auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
    EXPECT_EQ(EC_OK, local->Init("reserved-test", config));
    EXPECT_EQ(EC_OK, local->Open());
    auto backup = std::make_unique<ReservedBackup>();
    EXPECT_EQ(EC_OK, backup->Init("reserved-test", config));
    EXPECT_EQ(EC_OK, backup->Open());
    auto *raw = backup.get();
    manager.cache_backend_ = std::move(local);
    manager.persistent_backend_ = std::move(backup);
    manager.memory_primary_ = true;
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    return raw;
}
} // namespace

TEST_F(MetaStorageBackendManagerTest, ReservedWritePrecedesLocalAndDoesNotWaitForDurability) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    auto batch = MakeBatch({11});
    backup->before_reserve = [&] {
        CacheLocationMapVector found;
        EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager.cache_backend_->GetLocations(nullptr, {11}, found));
    };
    backup->before_publish = [&] {
        CacheLocationMapVector found;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.cache_backend_->GetLocations(nullptr, {11}, found));
        EXPECT_EQ(1u, found[0].size());
    };
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, batch));
    EXPECT_EQ(1u, backup->reservations);
    EXPECT_EQ(1u, backup->publications);
    EXPECT_EQ(0u, backup->syncs);
    EXPECT_FALSE(manager.Sync({11}));
    backup->durable = true;
    EXPECT_TRUE(manager.Sync({11}));
}

TEST_F(MetaStorageBackendManagerTest, MixedNoopLocationDeleteReportsStrictFailureBeforeCallingLocal) {
    MetaStorageBackendManager manager;
    auto local = std::make_unique<DeleteLocationsRecordingLocal>();
    auto *local_calls = local.get();
    auto *backup = InstallReservedBackup(manager, std::move(local));
    auto batch = MakeBatch({11, 12});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager.Put(nullptr, batch));
    backup->reserve_error = EC_OUT_OF_LIMIT;
    const auto publications = backup->publications;
    int32_t reclaimed = 99;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OUT_OF_LIMIT, EC_OK}),
              manager.Delete(nullptr, {11, 12, 13}, {{}, {"loc_12"}, {}}, reclaimed));
    EXPECT_EQ(0, reclaimed);
    EXPECT_EQ(0u, local_calls->deletion_calls);
    EXPECT_EQ(publications, backup->publications);
    CacheLocationMapVector locations;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              manager.cache_backend_->GetLocations(nullptr, {11, 12}, locations));
    EXPECT_EQ(1u, locations[0].count("loc_11"));
    EXPECT_EQ(1u, locations[1].count("loc_12"));
    const auto reservations = backup->reservations;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager.Delete(nullptr, {11, 13}, {{}, {}}, reclaimed));
    EXPECT_EQ(0, reclaimed);
    EXPECT_EQ(0u, local_calls->deletion_calls);
    EXPECT_EQ(reservations, backup->reservations);
}

TEST_F(MetaStorageBackendManagerTest, NoopLocationDeletesNeverReclaimPropertyOnlyKeys) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    auto property_only = MakeBatch({41});
    property_only.batch_locations[0].clear();
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), manager.Put(nullptr, property_only));
    const auto reservations = backup->reservations;
    int32_t reclaimed = 99;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager.Delete(nullptr, {41, 999}, {{}, {}}, reclaimed));
    EXPECT_EQ(0, reclaimed);
    EXPECT_EQ(reservations, backup->reservations);
    auto active = MakeBatch({42});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}), manager.Put(nullptr, active));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              manager.Delete(nullptr, {41, 42, 999}, {{}, {"loc_42"}, {}}, reclaimed));
    EXPECT_EQ(1, reclaimed);
    std::vector<bool> exists;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK, EC_OK}),
              manager.cache_backend_->Exists(nullptr, {41, 42, 999}, exists));
    EXPECT_EQ((std::vector<bool>{true, false, false}), exists);
    PropertyMapVector properties;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK}),
              manager.cache_backend_->GetProperties(nullptr, {41}, {"p0"}, properties));
    EXPECT_EQ("p0_41", properties[0].at("p0"));
}

TEST_F(MetaStorageBackendManagerTest, ReservedCapacityFailureDoesNotMutateLocal) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    auto batch = MakeBatch({12});
    backup->reserve_error = EC_OUT_OF_LIMIT;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OUT_OF_LIMIT}, manager.Put(nullptr, batch));
    EXPECT_EQ(0u, backup->publications);
    CacheLocationMapVector found;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager.GetLocations(nullptr, {12}, found));
    EXPECT_EQ(EC_OK, manager.GetHealth());
}

TEST_F(MetaStorageBackendManagerTest, ReservedPublicationFiltersLocalFailures) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager, std::make_unique<ReservedRejectSecondLocal>());
    auto batch = MakeBatch({13, 14});
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}), manager.Put(nullptr, batch));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}), backup->last_mask);
    CacheLocationMapVector found;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}), manager.GetLocations(nullptr, {13, 14}, found));
    EXPECT_EQ(EC_OK, manager.GetHealth());
}

TEST_F(MetaStorageBackendManagerTest, ReservedPublicationTimeoutKeepsHealthyLocalReadsAndLaterWritesAvailable) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager, std::make_unique<ReservedRejectSecondLocal>());
    backup->publish_error = EC_TIMEOUT;
    auto batch = MakeBatch({13, 14});
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT, EC_NOSPC}), manager.Put(nullptr, batch));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}), backup->last_mask);
    EXPECT_EQ(EC_OK, backup->GetHealth());
    EXPECT_EQ(EC_OK, manager.GetHealth());
    CacheLocationMapVector found;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}), manager.GetLocations(nullptr, {13, 14}, found));
    EXPECT_FALSE(manager.SyncAll());

    backup->publish_error = EC_OK;
    auto retry = MakeBatch({14});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, retry));
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager.GetLocations(nullptr, {13, 14}, found));
    backup->durable = true;
    EXPECT_TRUE(manager.SyncAll());
    EXPECT_EQ(EC_OK, manager.GetHealth());
}

TEST_F(MetaStorageBackendManagerTest, ReservedDeleteNoentTimeoutDoesNotFenceHealthyBackend) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    backup->publish_error = EC_TIMEOUT;
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, manager.Delete(nullptr, {18}));
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, backup->last_mask);
    EXPECT_EQ(EC_OK, manager.GetHealth());
    CacheLocationMapVector found;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager.GetLocations(nullptr, {18}, found));

    backup->publish_error = EC_OK;
    auto batch = MakeBatch({18});
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, batch));
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager.GetLocations(nullptr, {18}, found));
}

TEST_F(MetaStorageBackendManagerTest, ReservedPublicationTimeoutDoesNotHideBackendIoFailure) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    backup->publish_error = EC_TIMEOUT;
    backup->before_publish = [&] { backup->health = EC_IO_ERROR; };
    auto batch = MakeBatch({18});
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.Put(nullptr, batch));
    EXPECT_EQ(EC_IO_ERROR, manager.GetHealth());

    backup->publish_error = EC_OK;
    backup->before_publish = {};
    CacheLocationMapVector found;
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.GetLocations(nullptr, {18}, found));
    EXPECT_TRUE(found[0].empty());
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.Upsert(nullptr, batch));
}

TEST_F(MetaStorageBackendManagerTest, ReservedDeletingUpsertRequiresAdmissionBeforeChangingLocal) {
    for (const bool force_enqueue : {false, true}) {
        SCOPED_TRACE(force_enqueue);
        MetaStorageBackendManager manager;
        auto *backup = InstallReservedBackup(manager);
        manager.force_deleting_async_enqueue_ = force_enqueue;
        auto original = MakeBatch({18});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, original));
        auto deleting = MakeBatch({18});
        auto location = std::make_shared<CacheLocation>(*deleting.batch_locations[0].at("loc_18"));
        location->set_status(CLS_DELETING);
        deleting.batch_locations[0]["loc_18"] = std::move(location);
        deleting.batch_properties[0]["p0"] = "must-not-commit";
        deleting.batch_secondary_admission_indices = {0};

        backup->reserve_error = EC_OUT_OF_LIMIT;
        backup->best_effort_on_full = true;
        const auto publications = backup->publications;
        EXPECT_EQ(std::vector<ErrorCode>{EC_OUT_OF_LIMIT}, manager.Upsert(nullptr, deleting));
        EXPECT_EQ(1u, backup->strict_reservations);
        EXPECT_EQ(0u, backup->dropped_reservations);
        EXPECT_EQ(publications, backup->publications);
        CacheLocationMapVector found;
        PropertyMapVector properties;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Get(nullptr, {18}, found, properties));
        ASSERT_EQ(1u, found[0].size());
        EXPECT_EQ(CLS_SERVING, found[0].at("loc_18")->status());
        EXPECT_EQ("p0_18", properties[0].at("p0"));
        EXPECT_EQ(EC_OK, manager.GetHealth());

        auto ordinary = MakeBatch({19});
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, ordinary));
        EXPECT_EQ(1u, backup->dropped_reservations);
        backup->reserve_error = EC_OK;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Upsert(nullptr, deleting));
        EXPECT_EQ(2u, backup->strict_reservations);
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.GetLocations(nullptr, {18}, found));
        EXPECT_EQ(CLS_DELETING, found[0].at("loc_18")->status());
    }
}

TEST_F(MetaStorageBackendManagerTest, ReservedPublicationCannotPromoteFailedLocalItems) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager, std::make_unique<ReservedRejectSecondLocal>());
    backup->ignore_local_failures = true;
    auto batch = MakeBatch({13, 14});
    EXPECT_EQ((std::vector<ErrorCode>{EC_CORRUPTION, EC_NOSPC}), manager.Put(nullptr, batch));
    EXPECT_EQ(EC_CORRUPTION, manager.GetHealth());
    CacheLocationMapVector found;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOENT}),
              manager.cache_backend_->GetLocations(nullptr, {13, 14}, found));
    EXPECT_EQ((std::vector<ErrorCode>{EC_CORRUPTION, EC_CORRUPTION}), manager.GetLocations(nullptr, {13, 14}, found));
}

TEST_F(MetaStorageBackendManagerTest, ReservedMaintenanceRejectsFullQueueBeforePartialOrWholeLocalDelete) {
    for (const bool partial_delete : {false, true}) {
        SCOPED_TRACE(partial_delete);
        MetaStorageBackendManager manager;
        auto *backup = InstallReservedBackup(manager);
        auto batch = MakeBatch({20});
        if (partial_delete) {
            batch.batch_locations[0].emplace("sibling", MakeLocation("sibling", "uri_sibling"));
        }
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, batch));
        backup->reserve_error = EC_OUT_OF_LIMIT;
        backup->best_effort_on_full = true;
        const auto publications = backup->publications;
        int32_t reclaimed = -1;
        EXPECT_EQ(std::vector<ErrorCode>{EC_OUT_OF_LIMIT},
                  manager.DeleteLocationsForMaintenance(nullptr, {20}, {{"loc_20"}}, reclaimed, true));
        EXPECT_EQ(0, reclaimed);
        EXPECT_EQ(1u, backup->strict_reservations);
        EXPECT_EQ(0u, backup->dropped_reservations);
        EXPECT_EQ(publications, backup->publications);
        CacheLocationMapVector found;
        PropertyMapVector properties;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Get(nullptr, {20}, found, properties));
        EXPECT_EQ(partial_delete ? 2u : 1u, found[0].size());
        EXPECT_EQ(CLS_SERVING, found[0].at("loc_20")->status());
        EXPECT_EQ("p0_20", properties[0].at("p0"));
        EXPECT_EQ(EC_OK, manager.GetHealth());

        backup->reserve_error = EC_OK;
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
                  manager.DeleteLocationsForMaintenance(nullptr, {20}, {{"loc_20"}}, reclaimed, true));
        EXPECT_EQ(partial_delete ? 0 : 1, reclaimed);
        EXPECT_EQ(2u, backup->strict_reservations);
        const auto result = manager.GetLocations(nullptr, {20}, found);
        EXPECT_EQ(std::vector<ErrorCode>{partial_delete ? EC_OK : EC_NOENT}, result);
        if (partial_delete) {
            ASSERT_EQ(1u, found[0].size());
            EXPECT_EQ(1u, found[0].count("sibling"));
        }
    }
}

TEST_F(MetaStorageBackendManagerTest, ReservedMaintenanceKeepsPartialAndWholeDeleteOrder) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    auto batch = MakeBatch({15});
    batch.batch_locations[0].emplace("sibling", MakeLocation("sibling", "second"));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, batch));
    int32_t reclaimed = -1;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              manager.DeleteLocationsForMaintenance(nullptr, {15}, {{"loc_15"}}, reclaimed, true));
    EXPECT_EQ(0, reclaimed);
    EXPECT_EQ(MetaWriteKind::kDeleteLocations, backup->last_kind);
    EXPECT_EQ((LocationIdsPerKey{{"loc_15"}}), backup->last_ids);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              manager.DeleteLocationsForMaintenance(nullptr, {15}, {{"sibling"}}, reclaimed, true));
    EXPECT_EQ(1, reclaimed);
    EXPECT_EQ(MetaWriteKind::kDelete, backup->last_kind);
    CacheLocationMapVector found;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager.GetLocations(nullptr, {15}, found));
    EXPECT_EQ(0u, backup->syncs);
}

TEST_F(MetaStorageBackendManagerTest, ReservedMaintenanceKeepsEarlierSuccessWhenLaterAdmissionFails) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    auto batch = MakeBatch({15, 16});
    batch.batch_locations[0].emplace("sibling", MakeLocation("sibling", "second"));
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager.Put(nullptr, batch));
    backup->before_reserve = [&] { backup->reserve_error = EC_OUT_OF_LIMIT; };
    int32_t reclaimed = -1;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OUT_OF_LIMIT}),
              manager.DeleteLocationsForMaintenance(nullptr, {15, 16}, {{"loc_15"}, {"loc_16"}}, reclaimed, true));
    EXPECT_EQ(0, reclaimed);
    CacheLocationMapVector found;
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager.GetLocations(nullptr, {15, 16}, found));
    ASSERT_EQ(2u, found.size());
    EXPECT_EQ(0u, found[0].count("loc_15"));
    EXPECT_EQ(1u, found[0].count("sibling"));
    EXPECT_EQ(1u, found[1].count("loc_16"));
    EXPECT_EQ(EC_OK, manager.GetHealth());
}

TEST_F(MetaStorageBackendManagerTest, ReservedRecoveryAndStickyFailureGateAllReadPaths) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    auto batch = MakeBatch({16});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager.Put(nullptr, batch));
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    CacheLocationMapVector locations;
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, manager.GetLocations(nullptr, {16}, locations));
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, manager.Upsert(nullptr, batch));
    FieldMap aux;
    EXPECT_EQ(EC_OK, manager.GetMetaData(aux));
    EXPECT_EQ("available", aux["aux"]);
    manager.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
    backup->health = EC_IO_ERROR;
    PropertyMapVector properties;
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.Get(nullptr, {16}, locations, properties));
    EXPECT_TRUE(locations[0].empty());
    EXPECT_TRUE(properties[0].empty());
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.GetLocationsFromPrimary(nullptr, {16}, locations));
    CompactLocationsPerKey compact;
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR},
              manager.GetLocationValuesCompact(nullptr, batch.batch_keys.data(), 1, compact));
    EXPECT_TRUE(compact.values.empty());
    std::vector<bool> exists;
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.Exists(nullptr, {16}, exists));
    EXPECT_FALSE(exists[0]);
    MaintenanceScanBatch scan;
    EXPECT_EQ(EC_IO_ERROR, manager.ScanLocationsForMaintenance(nullptr, "0", 10, scan));
    KeyVector sampled;
    EXPECT_EQ(EC_IO_ERROR, manager.RandomSample(nullptr, 1, sampled));
    std::string cursor;
    EXPECT_EQ(EC_IO_ERROR, manager.ListPersistentKeys(nullptr, "0", 10, cursor, sampled));
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.Put(nullptr, batch));
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, manager.Delete(nullptr, {16}));
    EXPECT_FALSE(manager.SyncAll());
    EXPECT_EQ(EC_IO_ERROR, manager.GetMetaData(aux));
    EXPECT_TRUE(aux.empty());
}

TEST_F(MetaStorageBackendManagerTest, ReservedCompactHealthFailureClearsValuesAndRetainedViews) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    const KeyType keys[]{21, 22, 23};
    for (const bool read_views : {false, true}) {
        SCOPED_TRACE(read_views);
        for (const auto failure : {EC_TIMEOUT, EC_IO_ERROR}) {
            SCOPED_TRACE(failure);
            manager.recover_state_.store(failure == EC_TIMEOUT ? MetaStorageBackendManager::RecoverState::kRecover
                                                               : MetaStorageBackendManager::RecoverState::kRunning);
            backup->health = failure == EC_TIMEOUT ? EC_OK : failure;
            CompactLocationsPerKey compact(read_views);
            auto stale = MakeLocation("stale", "old_uri");
            std::weak_ptr<const CacheLocation> stale_owner = stale;
            if (read_views) {
                compact.HoldReadOwner(stale);
                compact.AppendReadView(CacheLocationReadView(stale));
            } else {
                compact.values.push_back(stale);
            }
            compact.FinishKey();
            stale.reset();
            ASSERT_TRUE(compact.IsValid(1));
            ASSERT_FALSE(stale_owner.expired());

            EXPECT_EQ(std::vector<ErrorCode>(3, failure), manager.GetLocationValuesCompact(nullptr, keys, 3, compact));
            ASSERT_TRUE(compact.IsValid(3));
            EXPECT_EQ((std::vector<size_t>{0, 0, 0, 0}), compact.offsets);
            EXPECT_TRUE(compact.values.empty());
            EXPECT_EQ(read_views, compact.ReadViewsRequested());
            EXPECT_TRUE(stale_owner.expired());
            for (size_t i = 0; i < 3; ++i) {
                EXPECT_TRUE(compact.ReadViews(i).empty());
            }

            EXPECT_TRUE(manager.GetLocationValuesCompact(nullptr, nullptr, 0, compact).empty());
            EXPECT_TRUE(compact.IsValid(0));
            EXPECT_EQ((std::vector<size_t>{0}), compact.offsets);
        }
    }
}

TEST_F(MetaStorageBackendManagerTest, BrokenReservedPublicationLatchesManagerIsolation) {
    MetaStorageBackendManager manager;
    auto *backup = InstallReservedBackup(manager);
    backup->malformed_publish = true;
    auto batch = MakeBatch({17});
    EXPECT_EQ(std::vector<ErrorCode>{EC_CORRUPTION}, manager.Put(nullptr, batch));
    EXPECT_EQ(EC_OK, backup->GetHealth());
    EXPECT_EQ(EC_CORRUPTION, manager.GetHealth());
    backup->malformed_publish = false;
    CacheLocationMapVector found;
    EXPECT_EQ(std::vector<ErrorCode>{EC_CORRUPTION}, manager.GetLocations(nullptr, {17}, found));
    EXPECT_EQ(std::vector<ErrorCode>{EC_CORRUPTION}, manager.Upsert(nullptr, batch));
    EXPECT_FALSE(manager.Sync({17}));
}

} // namespace kv_cache_manager
