#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <rocksdb/env.h>
#include <rocksdb/perf_context.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_local_backend.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/meta_storage_backend_manager.h"
#include "src/master/meta/metadata_encoding_pipeline.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/test/metadata_encoding_test_util.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {

class RecordingObserver : public MetadataMutationObserver {
public:
    void OnPreparedMutations(const std::string &instance, PreparedMetadataMutations batch) noexcept override {
        {
            std::lock_guard lock(mutex_);
            instance_id_ = instance;
            for (auto &mutation : batch) {
                mutations_.push_back(std::move(mutation));
            }
        }
        if (after_publish) {
            after_publish();
        }
    }
    std::function<void()> after_publish;
    void OnCaptureFailure(const std::string &) noexcept override { failed.store(true); }

    PreparedMetadataMutations Records() const {
        std::lock_guard lock(mutex_);
        return mutations_;
    }
    void Clear() {
        std::lock_guard lock(mutex_);
        mutations_.clear();
    }
    std::string InstanceId() const {
        std::lock_guard lock(mutex_);
        return instance_id_;
    }

    std::atomic<bool> failed{false};

private:
    mutable std::mutex mutex_;
    std::string instance_id_;
    PreparedMetadataMutations mutations_;
};

class FailedConditionalBackup : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Put(RequestContext *,
                               const KeyVector &keys,
                               const CacheLocationMapVector &,
                               const PropertyMapVector &,
                               const std::vector<ErrorCode> &) noexcept override {
        if (on_put) {
            on_put();
        }
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<ErrorCode> Upsert(RequestContext *,
                                  const KeyVector &keys,
                                  const CacheLocationMapVector &,
                                  const PropertyMapVector &,
                                  const std::vector<ErrorCode> &) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<ErrorCode>
    Delete(RequestContext *, const KeyVector &keys, const std::vector<ErrorCode> &) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<ErrorCode> DeleteLocations(RequestContext *,
                                           const KeyVector &keys,
                                           const LocationIdsPerKey &,
                                           const std::vector<ErrorCode> &) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<ErrorCode> DeleteLocationsForMaintenance(RequestContext *,
                                                         const KeyVector &keys,
                                                         const LocationIdsPerKey &,
                                                         const std::vector<ErrorCode> &) noexcept override {
        return std::vector<ErrorCode>(keys.size(), EC_TIMEOUT);
    }
    std::vector<ErrorCode> ForceDelete(RequestContext *, const KeyVector &keys) noexcept override {
        ++forced_deletes;
        return std::vector<ErrorCode>(keys.size(), EC_OK);
    }

    std::function<void()> on_put;
    int forced_deletes = 0;
};

class RejectSecondLocal : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Put(RequestContext *context,
                               const KeyVector &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties) noexcept override {
        std::vector<ErrorCode> gate(keys.size(), EC_OK);
        if (gate.size() > 1) {
            gate[1] = EC_NOSPC;
        }
        return MetaLocalBackend::Put(context, keys, locations, properties, gate);
    }
};

class MalformedLocal : public MetaLocalBackend {
public:
    std::vector<ErrorCode> Put(RequestContext *context,
                               const KeyVector &keys,
                               const CacheLocationMapVector &locations,
                               const PropertyMapVector &properties) noexcept override {
        MetaLocalBackend::Put(context, keys, locations, properties);
        return {};
    }
};

class MetaStorageBackendReplicationTest : public TESTBASE {
protected:
    void SetUp() override { Init(std::make_unique<MetaLocalBackend>()); }

    void Init(std::unique_ptr<MetaLocalBackend> local) {
        auto config = std::make_shared<MetaStorageBackendConfig>(META_LOCAL_BACKEND_TYPE_STR);
        ASSERT_EQ(EC_OK, local->Init("instance", config));
        ASSERT_EQ(EC_OK, local->Open());
        auto persistent = std::make_unique<FailedConditionalBackup>();
        ASSERT_EQ(EC_OK, persistent->Init("instance", config));
        ASSERT_EQ(EC_OK, persistent->Open());
        backup_ = persistent.get();
        manager_.cache_backend_ = std::move(local);
        manager_.persistent_backend_ = std::move(persistent);
        manager_.instance_id_ = "instance";
        manager_.memory_primary_ = true;
        manager_.replication_rocks_ = true;
        manager_.recover_state_.store(MetaStorageBackendManager::RecoverState::kRunning);
        manager_.opened_ = true;
        observer_ = std::make_shared<RecordingObserver>();
        manager_.SetMutationObserver(observer_);
    }

    static CacheLocationConstPtr Location(const std::string &id) {
        auto location = std::make_shared<CacheLocation>();
        location->set_id(id);
        location->set_status(CLS_SERVING);
        location->set_type(DataStorageType::DATA_STORAGE_TYPE_HF3FS);
        location->set_spec_size(1);
        location->set_location_specs({LocationSpec("default", "file:///cache/" + id)});
        return location;
    }

    static BatchMetaData Batch(const KeyVector &keys, const std::vector<std::string> &ids = {"one"}) {
        BatchMetaData batch;
        batch.batch_keys = keys;
        batch.batch_locations.resize(keys.size());
        batch.batch_properties.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            for (const auto &id : ids) {
                batch.batch_locations[i].emplace(id, Location(id));
            }
            batch.batch_properties[i]["BP#note"] = std::string("a\0b", 3);
        }
        return batch;
    }

    MetaStorageBackendManager manager_;
    FailedConditionalBackup *backup_ = nullptr;
    std::shared_ptr<RecordingObserver> observer_;
};

TEST_F(MetaStorageBackendReplicationTest, CapturesLocalResultBeforeFailedBackupAndOwnsEncodedFields) {
    auto batch = Batch({11});
    backup_->on_put = [&] {
        ASSERT_EQ(1, observer_->Records().size());
        EXPECT_EQ(11, observer_->Records()[0]->mutation.key);
    };
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    ASSERT_EQ(1, observer_->Records().size());
    const auto &mutation = observer_->Records()[0]->mutation;
    EXPECT_EQ(MetadataMutationKind::kPut, mutation.kind);
    EXPECT_EQ("instance", observer_->InstanceId());
    EXPECT_EQ(std::string("a\0b", 3), mutation.Fields().at("BP#note"));
    CacheLocationMap decoded;
    EXPECT_EQ(EC_OK, RedisLocationCodec().DeserializeFieldMap(mutation.Fields(), decoded, nullptr));
    ASSERT_EQ(1, decoded.count("one"));
    EXPECT_EQ(CLS_SERVING, decoded.at("one")->status());
    batch.batch_properties[0]["BP#note"] = "modified";
    EXPECT_EQ(std::string("a\0b", 3), mutation.Fields().at("BP#note"));
}

TEST_F(MetaStorageBackendReplicationTest, RejectedLocalItemsDoNotBecomeReplicationWrites) {
    Init(std::make_unique<RejectSecondLocal>());
    auto batch = Batch({11, 22});
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_NOSPC}), manager_.Put(nullptr, batch));
    ASSERT_EQ(1, observer_->Records().size());
    EXPECT_EQ(11, observer_->Records()[0]->mutation.key);
}

TEST_F(MetaStorageBackendReplicationTest, UpsertContainsOnlyDeterminedFields) {
    auto batch = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    observer_->Clear();
    BatchMetaData update;
    update.batch_keys = {11};
    update.batch_properties = {{{"BP#updated", "value"}}};
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, update));
    ASSERT_EQ(1, observer_->Records().size());
    EXPECT_EQ(MetadataMutationKind::kUpsert, observer_->Records()[0]->mutation.kind);
    EXPECT_EQ((FieldMap{{"BP#updated", "value"}}), observer_->Records()[0]->mutation.Fields());
}

TEST_F(MetaStorageBackendReplicationTest, AbsentWholeKeyDeleteStillReplicatesRevocation) {
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, manager_.Delete(nullptr, {11}));
    ASSERT_EQ(1, observer_->Records().size());
    EXPECT_EQ(MetadataMutationKind::kDelete, observer_->Records()[0]->mutation.kind);
    EXPECT_EQ(11, observer_->Records()[0]->mutation.key);
}

TEST_F(MetaStorageBackendReplicationTest, LastLocationDeletionCapturesFollowingWholeKeyReclamation) {
    auto batch = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    observer_->Clear();
    int32_t reclaimed = 0;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Delete(nullptr, {11}, {{"one"}}, reclaimed));
    EXPECT_EQ(1, reclaimed);
    ASSERT_EQ(2, observer_->Records().size());
    EXPECT_EQ(MetadataMutationKind::kDeleteLocations, observer_->Records()[0]->mutation.kind);
    EXPECT_EQ(std::vector<std::string>{"L#one"}, observer_->Records()[0]->mutation.EraseFields());
    EXPECT_EQ(MetadataMutationKind::kDelete, observer_->Records()[1]->mutation.kind);
}

TEST_F(MetaStorageBackendReplicationTest, EmptyLocationDeleteAndDiskOrphanCleanupDoNotEmitMutations) {
    auto batch = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    observer_->Clear();
    int32_t reclaimed = 0;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Delete(nullptr, {11}, {{}}, reclaimed));
    EXPECT_TRUE(observer_->Records().empty());
    KeyVector trimmed;
    EXPECT_EQ(EC_OK, manager_.TrimPersistentOrphans(nullptr, {22}, trimmed));
    EXPECT_EQ(KeyVector{22}, trimmed);
    EXPECT_EQ(1, backup_->forced_deletes);
    EXPECT_TRUE(observer_->Records().empty());
}

TEST_F(MetaStorageBackendReplicationTest, MaintenanceCapturesActualPartialAndWholeKeyActions) {
    auto batch = Batch({11}, {"one", "two"});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    observer_->Clear();
    int32_t reclaimed = 0;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK},
              manager_.DeleteLocationsForMaintenance(nullptr, {11}, {{"one"}}, reclaimed, true));
    ASSERT_EQ(1, observer_->Records().size());
    EXPECT_EQ(MetadataMutationKind::kDeleteLocations, observer_->Records()[0]->mutation.kind);
    EXPECT_EQ(std::vector<std::string>{"L#one"}, observer_->Records()[0]->mutation.EraseFields());
    observer_->Clear();
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK},
              manager_.DeleteLocationsForMaintenance(nullptr, {11}, {{"two"}}, reclaimed, true));
    ASSERT_EQ(1, observer_->Records().size());
    EXPECT_EQ(MetadataMutationKind::kDelete, observer_->Records()[0]->mutation.kind);
}

TEST_F(MetaStorageBackendReplicationTest, MalformedLocalResultsInvalidateCaptureWithoutPretendingNoMutation) {
    Init(std::make_unique<MalformedLocal>());
    auto batch = Batch({11});
    EXPECT_EQ(std::vector<ErrorCode>{EC_ERROR}, manager_.Put(nullptr, batch));
    EXPECT_TRUE(observer_->failed.load());
    EXPECT_TRUE(observer_->Records().empty());
    std::vector<bool> exists;
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.cache_backend_->Exists(nullptr, {11}, exists));
    ASSERT_EQ(1, exists.size());
    EXPECT_TRUE(exists[0]);
}

TEST_F(MetaStorageBackendReplicationTest, UnconfiguredOrRecoveringManagerDoesNotCapture) {
    manager_.SetMutationObserver(nullptr);
    auto batch = Batch({11});
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    EXPECT_TRUE(observer_->Records().empty());
    manager_.SetMutationObserver(observer_);
    manager_.recover_state_.store(MetaStorageBackendManager::RecoverState::kRecover);
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    EXPECT_TRUE(observer_->Records().empty());
}

class SharedMetadataEncodingTest : public TESTBASE {
protected:
    static void SetUpTestSuite() {
        (void)rocksdb::get_perf_context();
        (void)rocksdb::Env::Default();
    }

    void SetUp() override {
        static std::atomic<size_t> next{0};
        root_ = GetTestTempRootPath() + "/shared-metadata-" + std::to_string(getpid()) + "-" + std::to_string(next++);
        auto config = std::make_shared<MetaStorageBackendConfig>(META_CACHED_BACKEND_TYPE_STR);
        config->SetMemoryPrimary(true);
        config->SetStorageUri("rocksdb://" + root_ +
                              "?persistent_type=rocksdb&cache_type=local&capacity=16&"
                              "num_shard_bits=0&num_item_mutex_shard_bits=2&async_max_size=1");
        ASSERT_EQ(EC_OK, manager_.Init("instance", config));
        ASSERT_EQ(EC_OK, manager_.Open());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (manager_.GetRecoverState() != MetaStorageBackendManager::RecoverState::kRunning &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ASSERT_EQ(MetaStorageBackendManager::RecoverState::kRunning, manager_.GetRecoverState());
        rocks_ = dynamic_cast<MetaRocksBackend *>(manager_.persistent_backend_.get());
        ASSERT_NE(nullptr, rocks_);
        observer_ = std::make_shared<RecordingObserver>();
        manager_.SetMutationObserver(observer_);
    }

    void TearDown() override {
        (void)manager_.Close();
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }

    BatchMetaData Batch(const KeyVector &keys) const {
        BatchMetaData batch;
        batch.batch_keys = keys;
        batch.batch_locations.resize(keys.size());
        batch.batch_properties.resize(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            const auto id = "location-" + std::to_string(keys[i]);
            batch.batch_locations[i].emplace(id, MakeCountingLocation(id, serializations_));
            batch.batch_properties[i].emplace("BP#note", std::string("a\0b", 3));
        }
        return batch;
    }

    std::string root_;
    MetaStorageBackendManager manager_;
    MetaRocksBackend *rocks_ = nullptr;
    std::shared_ptr<RecordingObserver> observer_;
    std::shared_ptr<SerializationStats> serializations_ = std::make_shared<SerializationStats>();
};

TEST_F(SharedMetadataEncodingTest, UpsertSharesOneEncodingWithRocksAndOwnsFieldBytes) {
    auto batch = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, batch));
    ASSERT_TRUE(manager_.SyncAll());
    EXPECT_EQ(1, serializations_->count.load());
    ASSERT_EQ(1, observer_->Records().size());
    const auto snapshot = observer_->Records().front();
    batch.batch_locations.clear();
    batch.batch_properties.clear();
    EXPECT_EQ(std::string("a\0b", 3), snapshot->mutation.Fields().at("BP#note"));
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, rocks_->Get(nullptr, {11}, locations, properties));
    ASSERT_EQ(1, locations.size());
    EXPECT_EQ(1, locations[0].count("location-11"));
    EXPECT_EQ(std::string("a\0b", 3), properties[0].at("BP#note"));
}

TEST_F(SharedMetadataEncodingTest, PutSharesOneEncodingWithRocks) {
    auto batch = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    ASSERT_TRUE(manager_.SyncAll());
    EXPECT_EQ(1, serializations_->count.load());
    ASSERT_EQ(1, observer_->Records().size());
    EXPECT_EQ(MetadataMutationKind::kPut, observer_->Records().front()->mutation.kind);
}

TEST_F(SharedMetadataEncodingTest, SwapReplayAndRetirementReachReplicationAndRocksInOrder) {
    auto batch = Batch({11});
    const auto before = batch.batch_locations.front();
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Put(nullptr, batch));
    ASSERT_TRUE(manager_.SyncAll());
    observer_->Clear();

    auto tombstone = MakeCountingLocation("location-11", serializations_);
    tombstone->set_status(CLS_DELETING);
    const CacheLocationMap after{{tombstone->id(), tombstone}};
    ASSERT_EQ(EC_OK, manager_.CompareAndUpsertLocations(nullptr, 11, before, after));
    EXPECT_EQ(EC_MISMATCH, manager_.CompareAndUpsertLocations(nullptr, 11, before, after));
    ASSERT_TRUE(manager_.SyncAll());
    CacheLocationMapVector persisted;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, rocks_->Get(nullptr, {11}, persisted, properties));
    ASSERT_EQ(CLS_DELETING, persisted[0].at("location-11")->status());

    const auto [ec, removed] = manager_.RetireLocationTombstone(nullptr, 11, *tombstone);
    ASSERT_EQ(EC_OK, ec);
    EXPECT_TRUE(removed);
    ASSERT_TRUE(manager_.SyncAll());

    const auto records = observer_->Records();
    ASSERT_EQ(2u, records.size());
    EXPECT_EQ(MetadataMutationKind::kUpsert, records[0]->mutation.kind);
    EXPECT_EQ(MetadataMutationKind::kDeleteLocations, records[1]->mutation.kind);
    EXPECT_EQ(std::vector<std::string>{"L#location-11"}, records[1]->mutation.EraseFields());
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, rocks_->Get(nullptr, {11}, persisted, properties));
    EXPECT_TRUE(persisted[0].empty());
    EXPECT_EQ(std::string("a\0b", 3), properties[0].at("BP#note"));
}

TEST_F(SharedMetadataEncodingTest, SharedEncodingPreservesOpaqueLocationMetadata) {
    auto batch = Batch({11});
    auto location = std::const_pointer_cast<CacheLocation>(batch.batch_locations[0].at("location-11"));
    const std::string producer_meta("tag\0bytes", 9);
    location->set_cache_key_meta(producer_meta);
    auto user_data = std::make_shared<KvMetaObjectUserData>();
    user_data->userdata1 = 42;
    user_data->userdata2 = std::string("user\0data", 9);
    location->set_object_user_data(user_data);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, batch));
    ASSERT_TRUE(manager_.SyncAll());
    EXPECT_EQ(1, serializations_->count.load());
    const auto records = observer_->Records();
    ASSERT_EQ(1, records.size());
    CacheLocationMap decoded;
    ASSERT_EQ(EC_OK, RedisLocationCodec().DeserializeFieldMap(records[0]->mutation.Fields(), decoded, nullptr));
    ASSERT_EQ(1, decoded.count("location-11"));
    const auto &replicated = decoded.at("location-11");
    EXPECT_EQ(producer_meta, replicated->cache_key_meta());
    ASSERT_NE(nullptr, replicated->object_user_data());
    EXPECT_EQ(user_data->userdata1, replicated->object_user_data()->userdata1);
    EXPECT_EQ(user_data->userdata2, replicated->object_user_data()->userdata2);
    CacheLocationMapVector persisted;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, rocks_->Get(nullptr, {11}, persisted, properties));
    ASSERT_EQ(1, persisted.size());
    ASSERT_EQ(1, persisted[0].count("location-11"));
    EXPECT_EQ(producer_meta, persisted[0].at("location-11")->cache_key_meta());
    ASSERT_NE(nullptr, persisted[0].at("location-11")->object_user_data());
    EXPECT_EQ(user_data->userdata1, persisted[0].at("location-11")->object_user_data()->userdata1);
    EXPECT_EQ(user_data->userdata2, persisted[0].at("location-11")->object_user_data()->userdata2);
}

TEST_F(SharedMetadataEncodingTest, DroppedCleanupCannotConfirmDurableLocationDeletion) {
    auto first = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, first));
    ASSERT_TRUE(manager_.SyncAll());
    auto second = Batch({12});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, second));
    ASSERT_TRUE(manager_.SyncAll());
    int32_t reclaimed = 0;
    EXPECT_EQ(
        (std::vector<ErrorCode>{EC_OK, EC_OK}),
        manager_.DeleteLocationsForMaintenance(nullptr, {11, 12}, {{"location-11"}, {"location-12"}}, reclaimed, true));
    EXPECT_EQ(2, reclaimed);
    ASSERT_TRUE(manager_.SyncAll());
    EXPECT_FALSE(manager_.SyncDeletedLocations(nullptr, {11, 12}, {{"location-11"}, {"location-12"}}));
    CacheLocationMapVector persisted;
    PropertyMapVector properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), rocks_->Get(nullptr, {11, 12}, persisted, properties));
    EXPECT_FALSE(observer_->failed.load());
}

TEST_F(SharedMetadataEncodingTest, QueueDropStillPublishesEverySuccessfulLocalMutation) {
    auto batch = Batch({11, 12});
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager_.Upsert(nullptr, batch));
    ASSERT_TRUE(manager_.SyncAll());
    EXPECT_EQ(2, serializations_->count.load());
    ASSERT_EQ(2, observer_->Records().size());
    EXPECT_FALSE(observer_->failed.load());
    std::vector<bool> exists;
    EXPECT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager_.cache_backend_->Exists(nullptr, {11, 12}, exists));
    EXPECT_EQ((std::vector<bool>{true, true}), exists);
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT}), rocks_->Get(nullptr, {11, 12}, locations, properties));
    MetadataCheckpoint checkpoint;
    EXPECT_EQ(EC_MISMATCH, manager_.CreateCheckpoint(root_ + "/dropped-backup", checkpoint));
    EXPECT_TRUE(checkpoint.files.empty());
}

TEST_F(SharedMetadataEncodingTest, ForcedDeletingSubsetReusesOriginalEncoding) {
    auto batch = Batch({11, 12});
    batch.batch_secondary_admission_indices = {0};
    std::const_pointer_cast<CacheLocation>(batch.batch_locations[0].begin()->second)->set_status(CLS_DELETING);
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager_.Upsert(nullptr, batch));
    ASSERT_TRUE(manager_.SyncAll());
    EXPECT_EQ(2, serializations_->count.load());
    ASSERT_EQ(2, observer_->Records().size());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, rocks_->Get(nullptr, {11}, locations, properties));
    ASSERT_EQ(1, locations[0].size());
    EXPECT_EQ("location-11", locations[0].begin()->first);
    EXPECT_EQ(CLS_DELETING, locations[0].begin()->second->status());
    EXPECT_FALSE(observer_->failed.load());
}

TEST_F(SharedMetadataEncodingTest, RejectedDeletesCannotReappearInABootstrapCheckpoint) {
    auto window = std::make_shared<MetadataReplicationBuffer>();
    MetadataReplicationOrigin origin{"group", "primary", "history", "instance", "generation", "baseline", 1, 1};
    ASSERT_EQ(EC_OK, window->RegisterInstance("instance", origin));
    ASSERT_EQ(EC_OK, manager_.SetMutationObserver(nullptr));
    ASSERT_EQ(EC_OK, manager_.SetMutationObserver(window));
    MetadataEncodingPipeline::Options limits;
    limits.max_records = 1;
    auto bounded = std::make_shared<MetadataEncodingPipeline>("instance", rocks_, limits);
    ASSERT_EQ(EC_OK, bounded->Open());
    auto previous = std::atomic_exchange(&manager_.encoding_pipeline_, bounded);
    ASSERT_EQ(EC_OK, previous->Close());

    for (const auto key : {11, 12}) {
        auto batch = Batch({key});
        ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, batch));
        ASSERT_TRUE(manager_.SyncAll());
    }
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}), manager_.Delete(nullptr, {11, 12}));
    ASSERT_TRUE(manager_.SyncAll());
    const auto stats = window->Stats("instance");
    ASSERT_EQ(1u, stats.lanes.size());
    EXPECT_EQ(3u, stats.lanes.front().published_sequence);
    EXPECT_FALSE(stats.capture_failed);
    std::vector<bool> exists;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.cache_backend_->Exists(nullptr, {11}, exists));
    EXPECT_EQ(std::vector<bool>{false}, exists);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, rocks_->Exists(nullptr, {11}, exists));
    EXPECT_EQ(std::vector<bool>{true}, exists);

    MetadataCheckpoint checkpoint;
    EXPECT_EQ(EC_MISMATCH, manager_.CreateCheckpoint(root_ + "/stale", checkpoint));
    EXPECT_TRUE(checkpoint.files.empty());
    EXPECT_FALSE(std::filesystem::exists(root_ + "/stale"));
    auto next = Batch({13});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, next));
    ASSERT_TRUE(manager_.SyncAll());
    EXPECT_EQ(4u, window->Stats("instance").lanes.front().published_sequence);
    ASSERT_EQ(EC_OK, manager_.SetMutationObserver(nullptr));
    ASSERT_EQ(EC_OK, manager_.SetMutationObserver(observer_));
    EXPECT_EQ(EC_MISMATCH, manager_.CreateCheckpoint(root_ + "/reattached", checkpoint));
}

TEST_F(SharedMetadataEncodingTest, BootstrapCheckpointWaitsForPublishedEncodingAndQueuedWrite) {
    using namespace std::chrono_literals;
    struct Gate {
        std::promise<void> entered, resume;
        void Wait() {
            entered.set_value();
            resume.get_future().wait_for(std::chrono::seconds(5));
        }
    };
    auto encoder = std::make_shared<Gate>();
    auto writer = std::make_shared<Gate>();
    observer_->after_publish = [encoder] { encoder->Wait(); };
    rocks_->SetBeforeWriteHookForTesting([writer] {
        writer->Wait();
        return EC_OK;
    });
    auto batch = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, batch));
    ASSERT_EQ(std::future_status::ready, encoder->entered.get_future().wait_for(5s));
    ASSERT_EQ(1, observer_->Records().size());
    MetadataCheckpoint checkpoint;
    const auto path = root_ + "/export";
    auto creation = std::async(std::launch::async, [&] { return manager_.CreateCheckpoint(path, checkpoint); });
    EXPECT_EQ(std::future_status::timeout, creation.wait_for(50ms));
    encoder->resume.set_value();
    EXPECT_EQ(std::future_status::ready, writer->entered.get_future().wait_for(5s));
    EXPECT_EQ(std::future_status::timeout, creation.wait_for(50ms));
    writer->resume.set_value();
    ASSERT_EQ(EC_OK, creation.get());

    auto config = std::make_shared<MetaStorageBackendConfig>("rocksdb");
    config->SetStorageUri("rocksdb://" + root_ + "/destination");
    MetaRocksBackend destination;
    ASSERT_EQ(EC_OK, destination.Init("instance", config));
    ASSERT_EQ(EC_OK, destination.RestoreCheckpoint(checkpoint));
    ASSERT_EQ(EC_OK, destination.Open());
    PropertyMapVector properties;
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, destination.GetProperties(nullptr, {11}, {"BP#note"}, properties));
    ASSERT_EQ(1u, properties.size());
    EXPECT_EQ(std::string("a\0b", 3), properties.front().at("BP#note"));
}

TEST_F(SharedMetadataEncodingTest, UnhealthyBackupDoesNotSuppressCaptureOrChangeLocalSuccess) {
    rocks_->SetBeforeWriteHookForTesting([] { return EC_IO_ERROR; });
    auto first = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, first));
    ASSERT_FALSE(manager_.SyncAll());
    MetadataCheckpoint checkpoint;
    EXPECT_NE(EC_OK, manager_.CreateCheckpoint(root_ + "/failed", checkpoint));
    EXPECT_TRUE(checkpoint.files.empty());
    EXPECT_FALSE(std::filesystem::exists(root_ + "/failed"));
    auto second = Batch({12});
    EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, second));
    EXPECT_FALSE(manager_.SyncAll());
    EXPECT_EQ(2, serializations_->count.load());
    ASSERT_EQ(2, observer_->Records().size());
    EXPECT_EQ(12, observer_->Records().back()->mutation.key);
    EXPECT_FALSE(observer_->failed.load());
}

TEST_F(SharedMetadataEncodingTest, DetachingAFailedPipelineClearsItsObserverAndAllowsFreshAttachment) {
    const auto previous = std::atomic_load(&manager_.encoding_pipeline_);
    ASSERT_NE(nullptr, previous);
    previous->SetBeforeEncodeHookForTesting([] { throw std::runtime_error("encoding failed"); });
    auto first = Batch({11});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, first));
    ASSERT_FALSE(manager_.SyncAll());
    EXPECT_NE(EC_OK, manager_.SetMutationObserver(nullptr));
    EXPECT_EQ(nullptr, std::atomic_load(&manager_.encoding_pipeline_));
    EXPECT_EQ(nullptr, std::atomic_load(&manager_.mutation_observer_));
    EXPECT_FALSE(manager_.mutation_observer_enabled_.load());
    observer_->Clear();
    observer_->failed.store(false);
    ASSERT_EQ(EC_OK, manager_.SetMutationObserver(observer_));
    const auto current = std::atomic_load(&manager_.encoding_pipeline_);
    ASSERT_NE(nullptr, current);
    EXPECT_NE(previous, current);
    auto second = Batch({12});
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, manager_.Upsert(nullptr, second));
    ASSERT_TRUE(manager_.SyncAll());
    const auto records = observer_->Records();
    ASSERT_EQ(1, records.size());
    EXPECT_EQ(12, records[0]->mutation.key);
    EXPECT_FALSE(observer_->failed.load());
}

} // namespace
} // namespace kv_cache_manager
