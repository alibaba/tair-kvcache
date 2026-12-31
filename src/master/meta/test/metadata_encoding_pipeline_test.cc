#include <atomic>
#include <chrono>
#include <condition_variable>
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
#include <unistd.h>
#include <utility>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/config/meta_storage_backend_config.h"
#include "src/master/meta/common.h"
#include "src/master/meta/meta_rocks_backend.h"
#include "src/master/meta/metadata_encoding_pipeline.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/test/metadata_encoding_test_util.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {
using namespace std::chrono_literals;

class RecordingObserver final : public MetadataMutationObserver {
public:
    void OnPreparedMutations(const std::string &, PreparedMetadataMutations batch) noexcept override {
        std::lock_guard lock(mutex_);
        for (auto &record : batch) {
            records_.push_back(std::move(record));
        }
    }
    void OnCaptureFailure(const std::string &) noexcept override { failed.store(true); }

    PreparedMetadataMutations Records() const {
        std::lock_guard lock(mutex_);
        return records_;
    }

    std::atomic<bool> failed{false};

private:
    mutable std::mutex mutex_;
    PreparedMetadataMutations records_;
};

struct Gate {
    void Wait() {
        std::unique_lock lock(mutex);
        entered = true;
        changed.notify_all();
        changed.wait(lock, [&] { return released; });
    }
    bool Entered() {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, 5s, [&] { return entered; });
    }
    void Release() {
        std::lock_guard lock(mutex);
        released = true;
        changed.notify_all();
    }

    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false;
    bool released = false;
};

struct ReleaseOnExit {
    std::shared_ptr<Gate> gate;
    ~ReleaseOnExit() { gate->Release(); }
};

class MetadataEncodingPipelineTest : public TESTBASE {
protected:
    static void SetUpTestSuite() {
        (void)rocksdb::get_perf_context();
        (void)rocksdb::Env::Default();
    }

    void SetUp() override {
        static std::atomic<size_t> next{0};
        root_ = GetTestTempRootPath() + "/metadata-encoding-" + std::to_string(getpid()) + "-" + std::to_string(next++);
        auto config = std::make_shared<MetaStorageBackendConfig>(META_ROCKS_BACKEND_TYPE_STR);
        config->SetMemoryPrimary(true);
        config->SetStorageUri("rocksdb://" + root_ + "?async_sync_timeout_ms=2000");
        ASSERT_EQ(EC_OK, rocks_.Init("instance", config));
        ASSERT_EQ(EC_OK, rocks_.Open());
        observer_ = std::make_shared<RecordingObserver>();
    }

    void TearDown() override {
        if (pipeline_) {
            (void)pipeline_->Close();
        }
        (void)rocks_.Close();
        std::error_code ignored;
        std::filesystem::remove_all(root_, ignored);
    }

    void Open(MetadataEncodingPipeline::Options options = {}) {
        options.sync_timeout_ms = 2000;
        pipeline_ = std::make_unique<MetadataEncodingPipeline>("instance", &rocks_, options);
        ASSERT_EQ(EC_OK, pipeline_->Open());
    }

    std::vector<ErrorCode> Upsert(KeyType key,
                                  const CacheLocationMapVector &locations,
                                  const PropertyMapVector &properties,
                                  const std::vector<size_t> &force = {}) {
        return pipeline_->Submit(
            MetadataMutationKind::kUpsert, {key}, &locations, &properties, nullptr, {EC_OK}, force, observer_);
    }

    PropertyMap ReadProperties(KeyType key) {
        CacheLocationMapVector locations;
        PropertyMapVector properties;
        const auto results = rocks_.Get(nullptr, {key}, locations, properties);
        EXPECT_EQ(std::vector<ErrorCode>{EC_OK}, results);
        return properties.empty() ? PropertyMap{} : properties.front();
    }

    std::string root_;
    MetaRocksBackend rocks_;
    std::unique_ptr<MetadataEncodingPipeline> pipeline_;
    std::shared_ptr<RecordingObserver> observer_;
};

TEST_F(MetadataEncodingPipelineTest, SubmitReturnsBeforeEncodingAndOwnsTheRequestContainers) {
    Open();
    auto gate = std::make_shared<Gate>();
    std::future<std::vector<ErrorCode>> submitted;
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    auto stats = std::make_shared<SerializationStats>();
    CacheLocationMapVector locations{{{"one", MakeCountingLocation("one", stats)}}};
    PropertyMapVector properties{{{"BP#note", std::string("a\0b", 3)}}};
    submitted = std::async(std::launch::async, [&] { return Upsert(11, locations, properties); });
    const auto state = submitted.wait_for(1s);
    if (state != std::future_status::ready) {
        gate->Release();
    }
    ASSERT_EQ(std::future_status::ready, state);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, submitted.get());
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ(0, stats->count.load());
    EXPECT_GT(pipeline_->GetMemUsage(), 0);
    EXPECT_TRUE(observer_->Records().empty());
    locations.clear();
    properties[0]["BP#note"] = "changed";
    properties.clear();
    gate->Release();
    ASSERT_TRUE(pipeline_->SyncAll());
    EXPECT_EQ(std::string("a\0b", 3), ReadProperties(11).at("BP#note"));
    const auto records = observer_->Records();
    ASSERT_EQ(1, records.size());
    EXPECT_EQ(std::string("a\0b", 3), records[0]->mutation.Fields().at("BP#note"));
    EXPECT_EQ(1, stats->count.load());
    EXPECT_EQ(0, pipeline_->GetMemUsage());
}

TEST_F(MetadataEncodingPipelineTest, UpsertTransfersOnlyEligibleMapsAndPreservesBatchIndices) {
    Open();
    BatchMetaData batch;
    batch.batch_keys = {11, 12};
    batch.batch_indexs = {7, 8};
    batch.batch_secondary_admission_indices = {0};
    batch.batch_locations.resize(2);
    batch.batch_properties = {{{"BP#note", std::string(128, 'x')}}, {{"BP#note", "ignored"}}};
    const auto *value = &batch.batch_properties[0].at("BP#note");
    const std::vector<ErrorCode> previous{EC_OK, EC_NOSPC};
    ASSERT_EQ(previous, pipeline_->SubmitUpsert(batch, previous, batch.batch_secondary_admission_indices, observer_));
    EXPECT_EQ((KeyVector{11, 12}), batch.batch_keys);
    EXPECT_EQ((std::vector<int32_t>{7, 8}), batch.batch_indexs);
    EXPECT_EQ(std::vector<size_t>{0}, batch.batch_secondary_admission_indices);
    EXPECT_EQ("ignored", batch.batch_properties[1].at("BP#note"));
    ASSERT_TRUE(pipeline_->SyncAll());
    const auto records = observer_->Records();
    ASSERT_EQ(1u, records.size());
    EXPECT_EQ(value, &records[0]->mutation.Fields().at("BP#note"));
    EXPECT_EQ(std::string(128, 'x'), ReadProperties(11).at("BP#note"));
}

TEST_F(MetadataEncodingPipelineTest, IndependentWorkersProgressWhileAnotherLaneIsBlocked) {
    MetadataEncodingPipeline::Options options;
    options.lane_count = 4;
    options.worker_count = 2;
    Open(options);
    const KeyType blocked = 11;
    KeyType other = blocked + 1;
    while (HashKey(other) % 2 == HashKey(blocked) % 2) {
        ++other;
    }
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(blocked, CacheLocationMapVector(1), {{{"BP#value", "first"}}}));
    ASSERT_TRUE(gate->Entered());
    pipeline_->SetBeforeEncodeHookForTesting({});
    const CacheLocationMapVector locations(2);
    const PropertyMapVector properties{{{"BP#value", "second"}}, {{"BP#value", "independent"}}};
    const std::vector<ErrorCode> previous(2, EC_OK);
    ASSERT_EQ(previous,
              pipeline_->Submit(MetadataMutationKind::kUpsert,
                                {blocked, other},
                                &locations,
                                &properties,
                                nullptr,
                                previous,
                                {},
                                observer_));
    ASSERT_TRUE(pipeline_->Sync({other}));
    EXPECT_FALSE(pipeline_->IsReplicationDrained());
    EXPECT_EQ("independent", ReadProperties(other).at("BP#value"));
    ASSERT_EQ(1u, observer_->Records().size());
    gate->Release();
    ASSERT_TRUE(pipeline_->SyncAll());
    EXPECT_TRUE(pipeline_->IsReplicationDrained());
    EXPECT_EQ("second", ReadProperties(blocked).at("BP#value"));
    const auto records = observer_->Records();
    ASSERT_EQ(3u, records.size());
    EXPECT_EQ("first", records[1]->mutation.Fields().at("BP#value"));
    EXPECT_EQ("second", records[2]->mutation.Fields().at("BP#value"));
}

TEST_F(MetadataEncodingPipelineTest, RejectsInvalidFirstBatchWithoutChangingObserverIdentity) {
    MetadataEncodingPipeline::Options options;
    options.worker_count = options.lane_count = 4;
    Open(options);
    EXPECT_EQ(std::vector<ErrorCode>{EC_BADARGS}, Upsert(1, CacheLocationMapVector(1), PropertyMapVector(1), {1}));
    auto other = std::make_shared<RecordingObserver>();
    EXPECT_EQ(std::vector<ErrorCode>{EC_MISMATCH},
              pipeline_->Submit(MetadataMutationKind::kDelete, {1}, nullptr, nullptr, nullptr, {EC_OK}, {}, other));
    EXPECT_FALSE(pipeline_->IsReplicationDrained());
    EXPECT_EQ(EC_OK, pipeline_->Close());
    EXPECT_TRUE(observer_->failed.load());
    EXPECT_FALSE(other->failed.load());
    EXPECT_EQ(0u, pipeline_->GetMemUsage());
}

TEST_F(MetadataEncodingPipelineTest, EncodesLocationOnceOnAWorkerAndSharesItsFieldsWithRocks) {
    Open();
    const auto caller = std::hash<std::thread::id>{}(std::this_thread::get_id());
    auto stats = std::make_shared<SerializationStats>();
    CacheLocationMapVector locations{{{"one", MakeCountingLocation("one", stats)}}};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, locations, {{{"BP#value", "value"}}}));
    ASSERT_TRUE(pipeline_->SyncAll());
    EXPECT_EQ(1, stats->count.load());
    EXPECT_NE(caller, stats->thread.load());
    EXPECT_EQ("value", ReadProperties(11).at("BP#value"));
    const auto records = observer_->Records();
    ASSERT_EQ(1, records.size());
    EXPECT_EQ("value", records[0]->mutation.Fields().at("BP#value"));
}

TEST_F(MetadataEncodingPipelineTest, ReplacingALocationLeavesEarlierSnapshotsUnchanged) {
    Open();
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    auto stats = std::make_shared<SerializationStats>();
    CacheLocationMapVector locations{{{"one", MakeCountingLocation("one", stats)}}};
    PropertyMapVector properties{{{"BP#value", "first"}}};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, locations, properties));
    ASSERT_TRUE(gate->Entered());
    auto replacement = MakeCountingLocation("one", stats);
    replacement->set_status(CLS_DELETING);
    locations[0]["one"] = std::move(replacement);
    properties[0]["BP#value"] = "second";
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, locations, properties));
    locations.clear();
    properties.clear();
    gate->Release();
    ASSERT_TRUE(pipeline_->SyncAll());
    const auto records = observer_->Records();
    ASSERT_EQ(2, records.size());
    CacheLocationMap first;
    CacheLocationMap second;
    RedisLocationCodec codec;
    ASSERT_EQ(EC_OK, codec.DeserializeFieldMap(records[0]->mutation.Fields(), first, nullptr));
    ASSERT_EQ(EC_OK, codec.DeserializeFieldMap(records[1]->mutation.Fields(), second, nullptr));
    EXPECT_EQ(CLS_SERVING, first.at("one")->status());
    EXPECT_EQ(CLS_DELETING, second.at("one")->status());
    EXPECT_EQ("first", records[0]->mutation.Fields().at("BP#value"));
    EXPECT_EQ("second", records[1]->mutation.Fields().at("BP#value"));
    EXPECT_EQ(2, stats->count.load());
}

TEST_F(MetadataEncodingPipelineTest, LocationDeletionOwnsItsIdsUntilEncodingCompletes) {
    Open();
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    LocationIdsPerKey ids{{"one", "two"}};
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              pipeline_->Submit(
                  MetadataMutationKind::kDeleteLocations, {11}, nullptr, nullptr, &ids, {EC_OK}, {}, observer_));
    ASSERT_TRUE(gate->Entered());
    ids.clear();
    gate->Release();
    ASSERT_TRUE(pipeline_->SyncAll());
    const auto records = observer_->Records();
    ASSERT_EQ(1, records.size());
    EXPECT_EQ((std::vector<std::string>{"L#one", "L#two"}), records[0]->mutation.EraseFields());
}

TEST_F(MetadataEncodingPipelineTest, PreservesSuccessiveUpdatesAndDeletionOfTheSameKey) {
    Open();
    CacheLocationMapVector locations(1);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, locations, {{{"BP#value", "first"}}}));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, locations, {{{"BP#value", "second"}}}));
    ASSERT_EQ(
        std::vector<ErrorCode>{EC_OK},
        pipeline_->Submit(MetadataMutationKind::kDelete, {11}, nullptr, nullptr, nullptr, {EC_OK}, {}, observer_));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, locations, {{{"BP#last", "last"}}}));
    ASSERT_TRUE(pipeline_->SyncAll());
    EXPECT_EQ((PropertyMap{{"BP#last", "last"}}), ReadProperties(11));
    const auto records = observer_->Records();
    ASSERT_EQ(4, records.size());
    EXPECT_EQ("first", records[0]->mutation.Fields().at("BP#value"));
    EXPECT_EQ("second", records[1]->mutation.Fields().at("BP#value"));
    EXPECT_EQ(MetadataMutationKind::kDelete, records[2]->mutation.kind);
    EXPECT_EQ("last", records[3]->mutation.Fields().at("BP#last"));
}

TEST_F(MetadataEncodingPipelineTest, DiskOnlyDeleteFollowsPendingUpdatesWithoutReplicating) {
    Open();
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "old"}}}));
    ASSERT_TRUE(gate->Entered());
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, pipeline_->SubmitDiskDeletes({11}));
    gate->Release();
    ASSERT_TRUE(pipeline_->SyncAll());
    CacheLocationMapVector locations;
    PropertyMapVector properties;
    EXPECT_EQ(std::vector<ErrorCode>{EC_NOENT}, rocks_.Get(nullptr, {11}, locations, properties));
    const auto records = observer_->Records();
    ASSERT_EQ(1, records.size());
    EXPECT_EQ(MetadataMutationKind::kUpsert, records[0]->mutation.kind);
    EXPECT_FALSE(observer_->failed.load());
}

TEST_F(MetadataEncodingPipelineTest, DiskFailureAfterTrimAdmissionBlocksSyncButNotReplicationDrain) {
    Open();
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, pipeline_->SubmitDiskDeletes({11}));
    ASSERT_TRUE(gate->Entered());
    rocks_.SetBeforeWriteHookForTesting([] { return EC_IO_ERROR; });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK},
              rocks_.Put(nullptr, {12}, CacheLocationMapVector(1), {{{"BP#value", "fail"}}}));
    ASSERT_FALSE(rocks_.SyncAll());
    gate->Release();
    ASSERT_TRUE(pipeline_->Drain());
    EXPECT_FALSE(pipeline_->Sync({11}));
    EXPECT_EQ(std::vector<ErrorCode>{EC_IO_ERROR}, pipeline_->SubmitDiskDeletes({11}));
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(13, CacheLocationMapVector(1), {{{"BP#value", "deleting"}}}, {0}));
    ASSERT_TRUE(pipeline_->Drain());
    EXPECT_TRUE(pipeline_->IsReplicationDrained());
    EXPECT_FALSE(pipeline_->SyncAll());
    EXPECT_FALSE(observer_->failed.load());
    ASSERT_EQ(1, observer_->Records().size());
    EXPECT_EQ(13, observer_->Records()[0]->mutation.key);
}

TEST_F(MetadataEncodingPipelineTest, DisabledForceStillReportsDroppedCriticalWritesAsSyncFailure) {
    MetaRocksBackend bounded;
    auto config = std::make_shared<MetaStorageBackendConfig>(META_ROCKS_BACKEND_TYPE_STR);
    config->SetMemoryPrimary(true);
    config->SetStorageUri("rocksdb://" + root_ + "/bounded?async_max_size=1&async_sync_timeout_ms=2000");
    ASSERT_EQ(EC_OK, bounded.Init("instance", config));
    ASSERT_EQ(EC_OK, bounded.Open());
    MetadataEncodingPipeline::Options options;
    options.force_enqueue = false;
    options.sync_timeout_ms = 2000;
    MetadataEncodingPipeline pipeline("instance", &bounded, options);
    ASSERT_EQ(EC_OK, pipeline.Open());
    CacheLocationMapVector locations(2);
    PropertyMapVector properties{{{"BP#value", "one"}}, {{"BP#value", "two"}}};
    ASSERT_EQ((std::vector<ErrorCode>{EC_OK, EC_OK}),
              pipeline.Submit(MetadataMutationKind::kUpsert,
                              {11, 12},
                              &locations,
                              &properties,
                              nullptr,
                              {EC_OK, EC_OK},
                              {0, 1},
                              observer_));
    EXPECT_FALSE(pipeline.SyncAll());
    (void)pipeline.Close();
    EXPECT_TRUE(observer_->failed.load());
    ASSERT_EQ(2, observer_->Records().size());
    CacheLocationMapVector stored_locations;
    PropertyMapVector stored_properties;
    EXPECT_EQ((std::vector<ErrorCode>{EC_NOENT, EC_NOENT}),
              bounded.Get(nullptr, {11, 12}, stored_locations, stored_properties));
}

TEST_F(MetadataEncodingPipelineTest, SyncWaitsForPendingEncoding) {
    Open();
    auto gate = std::make_shared<Gate>();
    std::future<bool> synced;
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "value"}}}));
    ASSERT_TRUE(gate->Entered());
    synced = std::async(std::launch::async, [&] { return pipeline_->Sync({11}); });
    EXPECT_EQ(std::future_status::timeout, synced.wait_for(30ms));
    gate->Release();
    EXPECT_TRUE(synced.get());
    EXPECT_EQ("value", ReadProperties(11).at("BP#value"));
}

TEST_F(MetadataEncodingPipelineTest, SyncAllWaitsForEncodingAndTheRocksWriter) {
    Open();
    auto encoding = std::make_shared<Gate>();
    auto writing = std::make_shared<Gate>();
    std::future<bool> synced;
    ReleaseOnExit release_encoding{encoding};
    ReleaseOnExit release_writing{writing};
    pipeline_->SetBeforeEncodeHookForTesting([encoding] { encoding->Wait(); });
    rocks_.SetBeforeWriteHookForTesting([writing] {
        writing->Wait();
        return EC_OK;
    });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "value"}}}));
    ASSERT_TRUE(encoding->Entered());
    synced = std::async(std::launch::async, [&] { return pipeline_->SyncAll(); });
    EXPECT_EQ(std::future_status::timeout, synced.wait_for(30ms));
    encoding->Release();
    ASSERT_TRUE(writing->Entered());
    EXPECT_EQ(std::future_status::timeout, synced.wait_for(30ms));
    writing->Release();
    EXPECT_TRUE(synced.get());
}

TEST_F(MetadataEncodingPipelineTest, DrainWaitsForEncodingButDoesNotWaitForWal) {
    Open();
    auto encoding = std::make_shared<Gate>();
    auto writing = std::make_shared<Gate>();
    std::future<bool> drained;
    ReleaseOnExit release_encoding{encoding};
    ReleaseOnExit release_writing{writing};
    pipeline_->SetBeforeEncodeHookForTesting([encoding] { encoding->Wait(); });
    rocks_.SetBeforeWriteHookForTesting([writing] {
        writing->Wait();
        return EC_OK;
    });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "value"}}}));
    ASSERT_TRUE(encoding->Entered());
    drained = std::async(std::launch::async, [&] { return pipeline_->Drain(); });
    EXPECT_EQ(std::future_status::timeout, drained.wait_for(30ms));
    encoding->Release();
    ASSERT_TRUE(writing->Entered());
    EXPECT_EQ(std::future_status::ready, drained.wait_for(1s));
    writing->Release();
    EXPECT_TRUE(drained.get());
    ASSERT_TRUE(pipeline_->SyncAll());
}

TEST_F(MetadataEncodingPipelineTest, CloseDrainsAcceptedSnapshotsBeforeReturning) {
    Open();
    auto gate = std::make_shared<Gate>();
    std::future<ErrorCode> closed;
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "value"}}}));
    ASSERT_TRUE(gate->Entered());
    closed = std::async(std::launch::async, [&] { return pipeline_->Close(); });
    EXPECT_EQ(std::future_status::timeout, closed.wait_for(30ms));
    gate->Release();
    EXPECT_EQ(EC_OK, closed.get());
    ASSERT_TRUE(rocks_.SyncAll());
    EXPECT_EQ("value", ReadProperties(11).at("BP#value"));
    EXPECT_EQ(0, pipeline_->GetMemUsage());
}

TEST_F(MetadataEncodingPipelineTest, ConcurrentSubmitAndCloseReturnAllReservedCapacity) {
    MetadataEncodingPipeline::Options options;
    options.lane_count = 16;
    options.worker_count = 8;
    options.max_records = 256;
    options.max_bytes = 1u << 20;
    Open(options);
    auto gate = std::make_shared<Gate>();
    std::atomic<bool> start{false};
    std::atomic<size_t> entered{0};
    std::future<ErrorCode> closed;
    std::vector<std::future<std::vector<ErrorCode>>> producers;
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "first"}}}));
    ASSERT_TRUE(gate->Entered());
    for (size_t thread = 0; thread < 8; ++thread) {
        producers.push_back(std::async(std::launch::async, [&, thread] {
            KeyVector keys;
            CacheLocationMapVector locations(32);
            PropertyMapVector properties(32);
            for (size_t i = 0; i < properties.size(); ++i) {
                keys.push_back(1000 + thread * 32 + i);
                properties[i].emplace("BP#value", std::string(2048, 'x'));
            }
            while (!start.load()) {
                std::this_thread::yield();
            }
            entered.fetch_add(1);
            return pipeline_->Submit(MetadataMutationKind::kUpsert,
                                     keys,
                                     &locations,
                                     &properties,
                                     nullptr,
                                     std::vector<ErrorCode>(keys.size(), EC_OK),
                                     {},
                                     observer_);
        }));
    }
    closed = std::async(std::launch::async, [&] {
        while (entered.load() == 0) {
            std::this_thread::yield();
        }
        return pipeline_->Close();
    });
    start.store(true);
    EXPECT_EQ(std::future_status::timeout, closed.wait_for(30ms));
    gate->Release();
    EXPECT_EQ(EC_OK, closed.get());
    EXPECT_EQ(0, pipeline_->GetMemUsage());
    size_t accepted = 1;
    for (auto &producer : producers) {
        const auto results = producer.get();
        ASSERT_EQ(32, results.size());
        for (const auto error : results) {
            EXPECT_TRUE(error == EC_OK || error == EC_TIMEOUT || error == EC_ERROR);
            accepted += error == EC_OK;
        }
    }
    EXPECT_EQ(accepted, observer_->Records().size());
    EXPECT_EQ(0, pipeline_->GetMemUsage());
    EXPECT_EQ(std::vector<ErrorCode>{EC_ERROR}, Upsert(12, CacheLocationMapVector(1), {{{"BP#value", "after-close"}}}));
}

TEST_F(MetadataEncodingPipelineTest, QueueOverflowCreatesAnOrderedGapAndLeavesTheStreamRecoverable) {
    MetadataEncodingPipeline::Options options;
    options.max_records = 1;
    options.lane_count = 2;
    Open(options);
    MetadataReplicationBuffer::Options limits;
    limits.consumer_slots = 2;
    auto window = std::make_shared<MetadataReplicationBuffer>(limits);
    MetadataReplicationOrigin origin{"group", "primary", "history", "instance", "generation", "baseline", 1, 2};
    ASSERT_EQ(EC_OK, window->RegisterInstance("instance", origin));
    const auto stale = window->RegisterConsumer("instance", 0, 0, 0);
    const auto intact = window->RegisterConsumer("instance", 1, 0, 0);
    ASSERT_NE(0u, stale);
    ASSERT_NE(0u, intact);
    KeyType key = 0;
    while (HashKey(key) % 2 != 0) {
        ++key;
    }
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    auto submit = [&](const std::string &value) {
        CacheLocationMapVector locations(1);
        PropertyMapVector properties{{{"BP#value", value}}};
        return pipeline_->Submit(
            MetadataMutationKind::kUpsert, {key}, &locations, &properties, nullptr, {EC_OK}, {}, window);
    };
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, submit("first"));
    ASSERT_TRUE(gate->Entered());
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, submit("dropped"));
    const auto bytes = pipeline_->GetMemUsage();
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, submit("also-dropped"));
    EXPECT_EQ(bytes, pipeline_->GetMemUsage());
    EXPECT_FALSE(pipeline_->IsReplicationDrained());
    EXPECT_EQ(0u, window->Stats("instance").lanes[0].published_sequence);
    // The marker is still queued behind the first job. Export must already be fenced.
    MetadataCheckpoint checkpoint;
    EXPECT_EQ(EC_MISMATCH, rocks_.CreateCheckpoint(root_ + "/pending-gap", checkpoint));
    gate->Release();
    ASSERT_TRUE(pipeline_->Drain());
    const auto stats = window->Stats("instance");
    EXPECT_TRUE(stats.active);
    EXPECT_FALSE(stats.capture_failed);
    EXPECT_EQ(2u, stats.lanes[0].published_sequence);
    EXPECT_EQ(3u, stats.lanes[0].first_available_sequence);
    EXPECT_EQ(2, pipeline_->GetAsyncWriteStats().dropped_key_count);
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap,
              window->ReadForConsumer("instance", 0, 0, stale, 1, 4096).status);
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, window->ReadForConsumer("instance", 1, 0, intact, 1, 4096).status);
    EXPECT_EQ(0u, window->RegisterConsumer("instance", 0, 0, 1));
    const auto replacement = window->RegisterConsumer("instance", 0, 0, 2);
    ASSERT_NE(0u, replacement);
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, submit("after"));
    ASSERT_TRUE(pipeline_->SyncAll());
    EXPECT_TRUE(pipeline_->IsReplicationDrained());
    const auto batch = window->ReadForConsumer("instance", 0, 0, replacement, 1, 4096);
    ASSERT_EQ(1u, batch.records.size());
    EXPECT_EQ(3u, batch.records.front()->sequence);
    EXPECT_EQ("after", batch.records.front()->mutation.Fields().at("BP#value"));
    EXPECT_EQ("after", ReadProperties(key).at("BP#value"));
    EXPECT_EQ(EC_MISMATCH, rocks_.CreateCheckpoint(root_ + "/published-gap", checkpoint));
}

TEST_F(MetadataEncodingPipelineTest, OversizedBatchMarksAllAndOnlyAffectedLanesEvenAfterEarlyBudgetExit) {
    MetadataEncodingPipeline::Options options;
    options.max_bytes = 4096;
    options.worker_count = 2;
    options.lane_count = 3;
    Open(options);
    auto window = std::make_shared<MetadataReplicationBuffer>();
    MetadataReplicationOrigin origin{"group", "primary", "history", "instance", "generation", "baseline", 1, 3};
    ASSERT_EQ(EC_OK, window->RegisterInstance("instance", origin));
    KeyVector keys(3);
    for (size_t lane = 0; lane < keys.size(); ++lane) {
        while (HashKey(keys[lane]) % keys.size() != lane) {
            ++keys[lane];
        }
    }
    CacheLocationMapVector locations(3);
    PropertyMapVector values(3);
    values.front().emplace("BP#large", std::string(8192, 'x'));
    EXPECT_EQ((std::vector<ErrorCode>{EC_TIMEOUT, EC_TIMEOUT, EC_ERROR}),
              pipeline_->Submit(MetadataMutationKind::kUpsert,
                                keys,
                                &locations,
                                &values,
                                nullptr,
                                {EC_OK, EC_OK, EC_ERROR},
                                {},
                                window));
    ASSERT_TRUE(pipeline_->Drain());
    EXPECT_TRUE(pipeline_->IsReplicationDrained());
    EXPECT_FALSE(window->Stats("instance").capture_failed);
    for (const uint32_t lane : {0u, 1u}) {
        EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap,
                  window->ReadAfter("instance", lane, 0, 1, 4096).status);
        EXPECT_EQ(MetadataReplicationReadStatus::kWait, window->ReadAfter("instance", lane, 1, 1, 4096).status);
    }
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, window->ReadAfter("instance", 2, 0, 1, 4096).status);
}

TEST_F(MetadataEncodingPipelineTest, InFlightSnapshotsConsumeCapacityAndForcedAdmissionIsBounded) {
    MetadataEncodingPipeline::Options options;
    options.max_records = 1;
    Open(options);
    auto gate = std::make_shared<Gate>();
    ReleaseOnExit release{gate};
    pipeline_->SetBeforeEncodeHookForTesting([gate] { gate->Wait(); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "first"}}}));
    ASSERT_TRUE(gate->Entered());
    EXPECT_GT(pipeline_->GetMemUsage(), 0);
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT}, Upsert(12, CacheLocationMapVector(1), {{{"BP#value", "dropped"}}}));
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT},
              Upsert(13, CacheLocationMapVector(1), {{{"BP#value", "forced"}}}, {0}));
    gate->Release();
    (void)pipeline_->SyncAll();
    (void)pipeline_->Close();
    EXPECT_TRUE(observer_->failed.load());
    EXPECT_EQ("first", ReadProperties(11).at("BP#value"));
    EXPECT_EQ(0, pipeline_->GetMemUsage());
}

TEST_F(MetadataEncodingPipelineTest, ByteBudgetRejectsOversizedSnapshots) {
    MetadataEncodingPipeline::Options options;
    options.max_bytes = 4096;
    Open(options);
    EXPECT_EQ(std::vector<ErrorCode>{EC_TIMEOUT},
              Upsert(11, CacheLocationMapVector(1), {{{"BP#value", std::string(8192, 'x')}}}));
    (void)pipeline_->SyncAll();
    (void)pipeline_->Close();
    EXPECT_TRUE(observer_->failed.load());
    EXPECT_EQ(0, pipeline_->GetMemUsage());
}

TEST_F(MetadataEncodingPipelineTest, EncodingFailureInvalidatesCaptureAndSync) {
    Open();
    pipeline_->SetBeforeEncodeHookForTesting([] { throw std::runtime_error("encoding failed"); });
    ASSERT_EQ(std::vector<ErrorCode>{EC_OK}, Upsert(11, CacheLocationMapVector(1), {{{"BP#value", "value"}}}));
    EXPECT_FALSE(pipeline_->SyncAll());
    (void)pipeline_->Close();
    EXPECT_TRUE(observer_->failed.load());
    EXPECT_TRUE(observer_->Records().empty());
}

TEST_F(MetadataEncodingPipelineTest, StoppedReplicationWindowDoesNotStopTheLocalBackup) {
    Open();
    auto window = std::make_shared<MetadataReplicationBuffer>();
    window->Stop();
    CacheLocationMapVector locations(1);
    PropertyMapVector properties{{{"BP#value", "value"}}};
    ASSERT_EQ(
        std::vector<ErrorCode>{EC_OK},
        pipeline_->Submit(MetadataMutationKind::kUpsert, {11}, &locations, &properties, nullptr, {EC_OK}, {}, window));
    ASSERT_TRUE(pipeline_->SyncAll());
    EXPECT_EQ("value", ReadProperties(11).at("BP#value"));
}

} // namespace
} // namespace kv_cache_manager
