#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "src/master/common/unittest.h"
#include "src/master/meta/metadata_replication.h"
#include "src/master/meta/utils.h"

namespace kv_cache_manager {
namespace {

MetadataReplicationOrigin Origin(const std::string &instance = "instance", uint32_t lanes = 1) {
    MetadataReplicationOrigin origin;
    origin.group_id = "group";
    origin.source_id = "source-process";
    origin.history_id = "history";
    origin.instance_id = instance;
    origin.instance_generation = "generation";
    origin.baseline_id = "empty-baseline";
    origin.leader_epoch = 7;
    origin.lane_count = lanes;
    return origin;
}

MetadataMutation Mutation(KeyType key, std::string value = "value") {
    return {MetadataMutationKind::kUpsert, key, {{"BP#property", std::move(value)}}, {}};
}

TEST(MetadataReplicationTest, OwnsBytesAndKeepsLaneSequencesIndependent) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 2)));
    KeyType a = 0, b = 1;
    while (HashKey(a) % 2 != 0) {
        ++a;
    }
    while (HashKey(b) % 2 != 1) {
        ++b;
    }
    auto mutation = Mutation(a, std::string("a\0b", 3));
    window.OnMutations("instance", {mutation, Mutation(b), Mutation(a, "last")});
    mutation = Mutation(a, "changed");
    auto first = window.ReadAfter("instance", 0, 0, 10, 1u << 20);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, first.status);
    ASSERT_EQ(2, first.records.size());
    EXPECT_EQ(1, first.records[0]->sequence);
    EXPECT_EQ(2, first.records[1]->sequence);
    EXPECT_EQ(std::string("a\0b", 3), first.records[0]->mutation.Fields().at("BP#property"));
    auto other = window.ReadAfter("instance", 1, 0, 10, 1u << 20);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, other.status);
    ASSERT_EQ(1, other.records.size());
    EXPECT_EQ(1, other.records[0]->sequence);
    EXPECT_EQ(b, other.records[0]->mutation.key);
}

TEST(MetadataReplicationTest, PreparedPublicationSharesTheOriginalRecordAndPayload) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    auto record = std::make_shared<MetadataReplicationRecord>(Mutation(1, std::string("a\0b", 3)));
    const auto *field_bytes = record->mutation.Fields().at("BP#property").data();
    window.OnPreparedMutations("instance", {record});
    const auto batch = window.ReadAfter("instance", 0, 0, 10, 1u << 20);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
    ASSERT_EQ(1, batch.records.size());
    EXPECT_EQ(record.get(), batch.records[0].get());
    EXPECT_EQ(field_bytes, batch.records[0]->mutation.Fields().at("BP#property").data());
    EXPECT_TRUE(record->claimed.load());
    EXPECT_EQ(1, record->sequence);
    EXPECT_TRUE(window.Acknowledge("instance", 0, 1));
    EXPECT_EQ(std::string("a\0b", 3), record->mutation.Fields().at("BP#property"));
}

TEST(MetadataReplicationTest, ReusedPreparedRecordFailsWithoutChangingItsPublishedHeader) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("a", Origin("a")));
    ASSERT_EQ(EC_OK, window.RegisterInstance("b", Origin("b", 128)));
    auto record = std::make_shared<MetadataReplicationRecord>(Mutation(1));
    window.OnPreparedMutations("a", {record});
    ASSERT_EQ(1, record->sequence);
    const auto lane = record->lane_id;
    window.OnPreparedMutations("b", {record});
    EXPECT_TRUE(window.Stats("b").capture_failed);
    EXPECT_FALSE(window.Stats("a").capture_failed);
    EXPECT_EQ(lane, record->lane_id);
    EXPECT_EQ(1, record->sequence);
    const auto original = window.ReadAfter("a", 0, 0, 10, 1u << 20);
    ASSERT_EQ(1, original.records.size());
    EXPECT_EQ(record.get(), original.records[0].get());
}

TEST(MetadataReplicationTest, NullAndDuplicatePreparedItemsNeverPublishAPartialBatch) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("a", Origin("a")));
    ASSERT_EQ(EC_OK, window.RegisterInstance("b", Origin("b")));
    auto record = std::make_shared<MetadataReplicationRecord>(Mutation(1));
    window.OnPreparedMutations("a", {record, record});
    EXPECT_TRUE(window.Stats("a").capture_failed);
    EXPECT_EQ(0, window.Stats("a").buffered_records);
    EXPECT_EQ(0, record->sequence);
    window.OnPreparedMutations("b", {nullptr});
    EXPECT_TRUE(window.Stats("b").capture_failed);
    EXPECT_EQ(0, window.Stats().buffered_records);
}

TEST(MetadataReplicationTest, RegistrationIsIdempotentWithoutResettingProgress) {
    MetadataReplicationBuffer window;
    auto origin = Origin();
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", origin));
    window.OnMutations("instance", {Mutation(1)});
    EXPECT_EQ(EC_OK, window.RegisterInstance("instance", origin));
    EXPECT_EQ(1, window.Stats("instance").lanes[0].published_sequence);
    origin.registration_fingerprint = "different-registration";
    EXPECT_EQ(EC_MISMATCH, window.RegisterInstance("instance", origin));
    origin.registration_fingerprint.clear();
    origin.history_id = "different-history";
    EXPECT_EQ(EC_MISMATCH, window.RegisterInstance("instance", origin));
    EXPECT_EQ(1, window.Stats("instance").buffered_records);
}

TEST(MetadataReplicationTest, RegistrationCountIsBoundedWithoutBlockingAnExistingInstance) {
    MetadataReplicationBuffer::Options options;
    options.max_instances = 1;
    MetadataReplicationBuffer window(options);
    ASSERT_EQ(EC_OK, window.RegisterInstance("a", Origin("a")));
    EXPECT_EQ(EC_OK, window.RegisterInstance("a", Origin("a")));
    EXPECT_EQ(EC_OUT_OF_LIMIT, window.RegisterInstance("b", Origin("b")));
    window.UnregisterInstance("a");
    EXPECT_EQ(EC_OK, window.RegisterInstance("b", Origin("b")));
}

TEST(MetadataReplicationTest, SharedWindowTrimsOnlyAfterEveryProtectedConsumerAcknowledges) {
    MetadataReplicationBuffer::Options options;
    options.consumer_slots = 3;
    MetadataReplicationBuffer window(options);
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    const auto fast = window.RegisterConsumer("instance", 0, 0, 0);
    const auto slow = window.RegisterConsumer("instance", 0, 1, 0);
    ASSERT_NE(0, fast);
    ASSERT_NE(0, slow);
    window.OnMutations("instance", {Mutation(1), Mutation(2), Mutation(3)});

    EXPECT_FALSE(window.Acknowledge("instance", 0, 3));
    EXPECT_FALSE(window.AcknowledgeConsumer("instance", 0, 0, fast, 1));
    const auto all = window.ReadForConsumer("instance", 0, 0, fast, 3, 1u << 20);
    ASSERT_EQ(3, all.records.size());
    ASSERT_TRUE(window.AcknowledgeConsumer("instance", 0, 0, fast, 3));
    EXPECT_EQ(3, window.Stats().buffered_records);

    const auto first = window.ReadForConsumer("instance", 0, 1, slow, 1, 1u << 20);
    ASSERT_EQ(1, first.records.size());
    EXPECT_EQ(all.records.front().get(), first.records.front().get());
    EXPECT_FALSE(window.AcknowledgeConsumer("instance", 0, 1, slow, 2));
    ASSERT_TRUE(window.AcknowledgeConsumer("instance", 0, 1, slow, 1));
    EXPECT_EQ(2, window.Stats("instance").lanes[0].first_available_sequence);
    EXPECT_EQ(2, window.Stats().buffered_records);
    ASSERT_TRUE(window.RemoveConsumer("instance", 0, 1, slow));
    EXPECT_EQ(0, window.Stats().buffered_records);
}

TEST(MetadataReplicationTest, WindowPressureRevokesOnlyConsumersThatLoseTheirPrefix) {
    MetadataReplicationBuffer::Options options;
    options.max_records = 2;
    options.consumer_slots = 2;
    MetadataReplicationBuffer window(options);
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    const auto fast = window.RegisterConsumer("instance", 0, 0, 0);
    const auto slow = window.RegisterConsumer("instance", 0, 1, 0);
    ASSERT_NE(0, fast);
    ASSERT_NE(0, slow);
    window.OnMutations("instance", {Mutation(1), Mutation(2)});
    ASSERT_EQ(2, window.ReadForConsumer("instance", 0, 0, fast, 2, 1u << 20).records.size());
    ASSERT_EQ(2, window.ReadForConsumer("instance", 0, 1, slow, 2, 1u << 20).records.size());
    ASSERT_TRUE(window.AcknowledgeConsumer("instance", 0, 0, fast, 2));
    window.OnMutations("instance", {Mutation(3)});

    EXPECT_FALSE(window.Stats("instance").capture_failed);
    EXPECT_LE(window.Stats().buffered_records, options.max_records);
    EXPECT_FALSE(window.AcknowledgeConsumer("instance", 0, 1, slow, 2));
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap,
              window.ReadForConsumer("instance", 0, 1, slow, 2, 1u << 20).status);
    const auto next = window.ReadForConsumer("instance", 0, 0, fast, 2, 1u << 20);
    ASSERT_EQ(1, next.records.size());
    EXPECT_EQ(3, next.records.front()->sequence);
    EXPECT_TRUE(window.AcknowledgeConsumer("instance", 0, 0, fast, 3));
}

TEST(MetadataReplicationTest, WindowPressurePrefersLaggingConsumerOverInFlightLane) {
    // Exercise both stripe orders. Only the stalled consumer still needs the backlog.
    for (uint32_t backlog : {0u, 1u}) {
        const uint32_t inflight = 1 - backlog;
        MetadataReplicationBuffer::Options options;
        options.max_records = 3;
        options.consumer_slots = 3;
        MetadataReplicationBuffer window(options);
        ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 2)));
        const auto fast = window.RegisterConsumer("instance", backlog, 0, 0);
        const auto slow = window.RegisterConsumer("instance", backlog, 1, 0);
        const auto pending = window.RegisterConsumer("instance", inflight, 0, 0);
        const auto sibling = window.RegisterConsumer("instance", inflight, 2, 0);
        ASSERT_NE(0, window.RegisterConsumer("instance", inflight, 1, 0));
        KeyType key = 0;
        while (HashKey(key) % 2 != backlog) {
            ++key;
        }
        KeyType other = 0;
        while (HashKey(other) % 2 != inflight) {
            ++other;
        }
        window.OnMutations("instance", {Mutation(key), Mutation(key), Mutation(other)});
        ASSERT_EQ(2, window.ReadForConsumer("instance", backlog, 0, fast, 2, 4096).records.size());
        ASSERT_TRUE(window.AcknowledgeConsumer("instance", backlog, 0, fast, 2));
        ASSERT_EQ(1, window.ReadForConsumer("instance", inflight, 2, sibling, 1, 4096).records.size());
        ASSERT_TRUE(window.AcknowledgeConsumer("instance", inflight, 2, sibling, 1));
        ASSERT_EQ(1, window.ReadForConsumer("instance", inflight, 0, pending, 1, 4096).records.size());

        window.OnMutations("instance", {Mutation(key)});
        EXPECT_TRUE(window.AcknowledgeConsumer("instance", inflight, 0, pending, 1));
        EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap,
                  window.ReadForConsumer("instance", backlog, 1, slow, 1, 4096).status);
        EXPECT_EQ(2, window.Stats().buffered_records);
    }
}

TEST(MetadataReplicationTest, ReplacementRequiresCoveredStartAndRejectsRetiredGeneration) {
    MetadataReplicationBuffer::Options options;
    options.consumer_slots = 2;
    MetadataReplicationBuffer window(options);
    auto origin = Origin();
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", origin));
    const auto old = window.RegisterConsumer("instance", 0, 0, 0);
    ASSERT_NE(0, old);
    window.OnMutations("instance", {Mutation(1), Mutation(2), Mutation(3)});
    ASSERT_EQ(2, window.ReadForConsumer("instance", 0, 0, old, 2, 1u << 20).records.size());
    ASSERT_TRUE(window.AcknowledgeConsumer("instance", 0, 0, old, 2));
    EXPECT_EQ(0, window.RegisterConsumer("instance", 0, 0, 1, old));
    EXPECT_EQ(0, window.RegisterConsumer("instance", 0, 0, 4, old));
    EXPECT_EQ(0, window.RegisterConsumer("instance", 0, 0, 2));
    EXPECT_EQ(1, window.ReadForConsumer("instance", 0, 0, old, 2, 1u << 20).records.size());

    const auto replacement = window.RegisterConsumer("instance", 0, 0, 2, old);
    ASSERT_NE(0, replacement);
    ASSERT_NE(old, replacement);
    EXPECT_EQ(0, window.RegisterConsumer("instance", 0, 0, 2, old));
    EXPECT_FALSE(window.AcknowledgeConsumer("instance", 0, 0, old, 3));
    EXPECT_FALSE(window.AcknowledgeConsumer("instance", 0, 0, replacement, 3));
    EXPECT_FALSE(window.RemoveConsumer("instance", 0, 0, old));
    EXPECT_EQ(1, window.Stats().buffered_records);

    window.UnregisterInstance("instance");
    origin.instance_generation = "replacement-instance";
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", origin));
    ASSERT_NE(0, window.RegisterConsumer("instance", 0, 0, 0));
    EXPECT_FALSE(window.AcknowledgeConsumer("instance", 0, 0, replacement, 2));
}

TEST(MetadataReplicationTest, RecoveryReceiptCannotSubstituteForAnAppliedHandoffPosition) {
    MetadataReplicationBuffer::Options options;
    options.consumer_slots = 2;
    MetadataReplicationBuffer window(options);
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    const auto live = window.RegisterConsumer("instance", 0, 0, 0);
    const auto recovery = window.RegisterConsumer("instance", 0, 1, 0);
    ASSERT_NE(0, live);
    ASSERT_NE(0, recovery);
    window.OnMutations("instance", {Mutation(1), Mutation(2), Mutation(3)});
    ASSERT_EQ(3, window.ReadForConsumer("instance", 0, 0, live, 3, 1u << 20).records.size());
    ASSERT_TRUE(window.AcknowledgeConsumer("instance", 0, 0, live, 3));
    ASSERT_EQ(2, window.ReadForConsumer("instance", 0, 1, recovery, 2, 1u << 20).records.size());
    ASSERT_TRUE(window.AcknowledgeConsumer("instance", 0, 1, recovery, 2));
    ASSERT_EQ(3, window.Stats("instance").lanes[0].first_available_sequence);

    EXPECT_EQ(0, window.RegisterConsumer("instance", 0, 1, 1, recovery));
    const auto streaming = window.RegisterConsumer("instance", 0, 1, 2, recovery);
    ASSERT_NE(0, streaming);
    EXPECT_FALSE(window.RemoveConsumer("instance", 0, 1, recovery));
    EXPECT_FALSE(window.AcknowledgeConsumer("instance", 0, 1, streaming, 3));
    const auto next = window.ReadForConsumer("instance", 0, 1, streaming, 2, 1u << 20);
    ASSERT_EQ(1, next.records.size());
    EXPECT_EQ(3, next.records.front()->sequence);
    ASSERT_TRUE(window.AcknowledgeConsumer("instance", 0, 1, streaming, 3));
    EXPECT_EQ(0, window.Stats().buffered_records);
}

TEST(MetadataReplicationTest, OversizedMutationRevokesOnlyConsumersOnTheBrokenLane) {
    MetadataReplicationBuffer::Options options;
    options.max_batch_bytes = 256;
    options.consumer_slots = 2;
    MetadataReplicationBuffer window(options);
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 2)));
    auto lane0_key = KeyType{0};
    while (HashKey(lane0_key) % 2 != 0) {
        ++lane0_key;
    }
    const auto lane0 = window.RegisterConsumer("instance", 0, 0, 0);
    const auto lane1 = window.RegisterConsumer("instance", 1, 0, 0);
    ASSERT_NE(0, lane0);
    ASSERT_NE(0, lane1);
    window.OnMutations("instance", {Mutation(lane0_key, std::string(512, 'x'))});
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap,
              window.ReadForConsumer("instance", 0, 0, lane0, 1, 256).status);
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, window.ReadForConsumer("instance", 1, 0, lane1, 1, 256).status);
    EXPECT_FALSE(window.Stats("instance").capture_failed);
}

TEST(MetadataReplicationTest, RecordLimitEvictsOldWindowAndExposesMissingRange) {
    MetadataReplicationBuffer window({2, 1u << 20});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    window.OnMutations("instance", {Mutation(1), Mutation(2), Mutation(3)});
    EXPECT_EQ(2, window.Stats().buffered_records);
    auto missing = window.ReadAfter("instance", 0, 0, 10, 1u << 20);
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, missing.status);
    EXPECT_EQ(2, missing.first_available_sequence);
    auto retained = window.ReadAfter("instance", 0, 1, 10, 1u << 20);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, retained.status);
    ASSERT_EQ(2, retained.records.size());
    EXPECT_EQ(2, retained.records[0]->sequence);
    EXPECT_EQ(3, retained.records[1]->sequence);
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, window.ReadAfter("instance", 0, 3, 10, 1u << 20).status);
}

TEST(MetadataReplicationTest, ByteLimitAppliesAcrossInstances) {
    MetadataReplicationBuffer window({10, 4096});
    ASSERT_EQ(EC_OK, window.RegisterInstance("a", Origin("a")));
    ASSERT_EQ(EC_OK, window.RegisterInstance("b", Origin("b")));
    window.OnMutations("a", {Mutation(1, std::string(2000, 'a'))});
    window.OnMutations("b", {Mutation(2, std::string(2000, 'b'))});
    EXPECT_LE(window.Stats().buffered_bytes, 4096);
    EXPECT_EQ(1, window.Stats().buffered_records);
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, window.ReadAfter("a", 0, 0, 10, 4096).status);
    EXPECT_EQ(MetadataReplicationReadStatus::kBatch, window.ReadAfter("b", 0, 0, 10, 4096).status);
}

TEST(MetadataReplicationTest, ReclaimedBudgetCannotBeStolenBeforeThePendingPublication) {
    // A payload deleter publishes a competing record as soon as the old one is freed.
    // Previously this stole the reservation on every retry and permanently failed the stream.
    // Exercise both limits without relying on scheduling or on the size of a particular batch.
    for (const bool byte_limited : {false, true}) {
        bool competing = false;
        MetadataReplicationBuffer window({byte_limited ? 32u : 1u, 4096});
        ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
        const std::string payload(byte_limited ? 2048 : 16, 'x');
        std::vector<PreparedMetadataMutations> contenders(9);
        for (size_t i = 0; i < contenders.size(); ++i) {
            auto reclaim = [&, i](MetadataReplicationRecord *record) {
                delete record;
                if (competing && i + 1 < contenders.size()) {
                    window.OnPreparedMutations("instance", std::move(contenders[i + 1]));
                }
            };
            contenders[i].push_back(std::shared_ptr<MetadataReplicationRecord>(
                new MetadataReplicationRecord(Mutation(i, payload)), reclaim));
        }
        window.OnPreparedMutations("instance", std::move(contenders[0]));
        ASSERT_EQ(1, window.Stats().buffered_records);
        auto pending = std::make_shared<MetadataReplicationRecord>(Mutation(100, payload));
        competing = true;
        window.OnPreparedMutations("instance", {pending});
        competing = false;

        ASSERT_FALSE(window.Stats("instance").capture_failed);
        EXPECT_EQ(2, pending->sequence);
        EXPECT_EQ(1, window.Stats().buffered_records);
        EXPECT_LE(window.Stats().buffered_bytes, 4096);
        const auto gap = window.ReadAfter("instance", 0, 1, 1, 4096);
        EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, gap.status);
        EXPECT_EQ(3, gap.first_available_sequence);
        const auto tail = window.ReadAfter("instance", 0, 2, 1, 4096);
        ASSERT_EQ(MetadataReplicationReadStatus::kBatch, tail.status);
        ASSERT_EQ(1, tail.records.size());
        EXPECT_EQ(1, tail.records[0]->mutation.key);
        EXPECT_EQ(3, tail.records[0]->sequence);
        ASSERT_TRUE(window.Acknowledge("instance", 0, 3));
        EXPECT_EQ(0, window.Stats().buffered_bytes);
    }
}

TEST(MetadataReplicationTest, AcknowledgmentReleasesOwnedWindowWithoutInvalidatingInFlightRecords) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    window.OnMutations("instance", {Mutation(1), Mutation(2)});
    auto batch = window.ReadAfter("instance", 0, 0, 1, 1u << 20);
    ASSERT_EQ(1, batch.records.size());
    EXPECT_FALSE(window.Acknowledge("instance", 0, 3));
    EXPECT_EQ(2, window.Stats().buffered_records);
    EXPECT_TRUE(window.Acknowledge("instance", 0, 1));
    EXPECT_EQ(1, window.Stats().buffered_records);
    EXPECT_EQ(1, batch.records[0]->mutation.key);
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, window.ReadAfter("instance", 0, 0, 10, 1u << 20).status);
    EXPECT_TRUE(window.Acknowledge("instance", 0, 0));
    EXPECT_TRUE(window.Acknowledge("instance", 0, 2));
    EXPECT_EQ(0, window.Stats().buffered_records);
}

TEST(MetadataReplicationTest, OversizedMutationLeavesAGapAndReleasesTheLaneBudget) {
    MetadataReplicationBuffer window({10, 1024});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    window.OnMutations("instance", {Mutation(1)});
    ASSERT_EQ(1, window.Stats().buffered_records);
    int notifications = 0;
    window.SetWakeCallback([&](const auto &, uint32_t lane) {
        EXPECT_EQ(0, lane);
        ++notifications;
    });
    window.OnMutations("instance", {Mutation(2, std::string(4096, 'x'))});
    EXPECT_EQ(1, notifications);
    EXPECT_FALSE(window.Stats("instance").capture_failed);
    EXPECT_EQ(0, window.Stats().buffered_records);
    EXPECT_EQ(0, window.Stats().buffered_bytes);
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, window.ReadAfter("instance", 0, 1, 10, 4096).status);
    EXPECT_EQ(MetadataReplicationReadStatus::kWait, window.ReadAfter("instance", 0, 2, 10, 4096).status);
    window.OnMutations("instance", {Mutation(3)});
    EXPECT_EQ(2, notifications);
    const auto tail = window.ReadAfter("instance", 0, 2, 10, 4096);
    ASSERT_EQ(1, tail.records.size());
    EXPECT_EQ(3, tail.records.front()->sequence);
}

TEST(MetadataReplicationTest, WireBudgetUsesPayloadNotReservedCapacityAndRetainsTheTailAfterAGap) {
    MetadataReplicationBuffer::Options options;
    options.max_batch_bytes = 1024;
    MetadataReplicationBuffer window(options);
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    auto mutation = Mutation(1);
    mutation.fields.at("BP#property").reserve(4096);
    auto record = std::make_shared<MetadataReplicationRecord>(std::move(mutation));
    window.OnPreparedMutations("instance", {record});
    EXPECT_GE(window.Stats().buffered_bytes, 4096);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, window.ReadAfter("instance", 0, 0, 1, 1024).status);
    window.OnMutations("instance", {Mutation(2), Mutation(3, std::string(1024, 'x')), Mutation(4)});
    const auto stats = window.Stats("instance");
    EXPECT_FALSE(stats.capture_failed);
    ASSERT_EQ(1, stats.lanes.size());
    EXPECT_EQ(4, stats.lanes.front().published_sequence);
    EXPECT_EQ(4, stats.lanes.front().first_available_sequence);
    EXPECT_EQ(0, stats.lanes.front().acknowledged_sequence);
    EXPECT_EQ(1, stats.buffered_records);
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, window.ReadAfter("instance", 0, 2, 10, 1024).status);
    const auto tail = window.ReadAfter("instance", 0, 3, 10, 1024);
    ASSERT_EQ(1, tail.records.size());
    EXPECT_EQ(4, tail.records.front()->mutation.key);
    ASSERT_TRUE(window.Acknowledge("instance", 0, 4));
    EXPECT_EQ(0, window.Stats().buffered_bytes);
}

TEST(MetadataReplicationTest, ReadAfterUsesRetainedLaneOffsetAndBatchBudget) {
    MetadataReplicationBuffer window({8, 1u << 20});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    for (int key = 1; key <= 10; ++key) {
        window.OnMutations("instance", {Mutation(key, std::string(600, 'a'))});
    }
    const auto batch = window.ReadAfter("instance", 0, 8, 10, 1024);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
    EXPECT_EQ(3, batch.first_available_sequence);
    ASSERT_EQ(1, batch.records.size());
    EXPECT_EQ(9, batch.records.front()->sequence);
    ASSERT_TRUE(window.Acknowledge("instance", 0, 6));
    const auto tail = window.ReadAfter("instance", 0, 9, 10, 1024);
    ASSERT_EQ(1, tail.records.size());
    EXPECT_EQ(10, tail.records.front()->sequence);
}

TEST(MetadataReplicationTest, CaptureFailureIsStickyAndIsolatedToRegisteredInstance) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("a", Origin("a")));
    ASSERT_EQ(EC_OK, window.RegisterInstance("b", Origin("b")));
    window.OnMutations("a", {Mutation(1)});
    window.OnCaptureFailure("a");
    window.OnMutations("b", {Mutation(2)});
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, window.ReadAfter("a", 0, 0, 10, 4096).status);
    EXPECT_EQ(MetadataReplicationReadStatus::kBatch, window.ReadAfter("b", 0, 0, 10, 4096).status);
    EXPECT_EQ(EC_MISMATCH, window.RegisterInstance("a", Origin("a")));
}

TEST(MetadataReplicationTest, NotificationsCanReadProgressWithoutDeadlock) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    int publications = 0, failures = 0;
    window.SetWakeCallback([&](const MetadataReplicationOrigin &origin, uint32_t lane) {
        EXPECT_EQ("instance", origin.instance_id);
        const auto stats = window.Stats(origin.instance_id);
        if (lane == std::numeric_limits<uint32_t>::max()) {
            ++failures;
            EXPECT_TRUE(stats.capture_failed);
        } else {
            ++publications;
            EXPECT_EQ(0, lane);
            EXPECT_EQ(1, stats.buffered_records);
        }
    });
    window.OnMutations("instance", {Mutation(1)});
    window.OnCaptureFailure("instance");
    EXPECT_EQ(1, publications);
    EXPECT_EQ(1, failures);
}

TEST(MetadataReplicationTest, ConcurrentProducersPublishUniqueContiguousPositions) {
    MetadataReplicationBuffer window({4096, 4u << 20});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    std::vector<std::thread> writers;
    for (int thread = 0; thread < 4; ++thread) {
        writers.emplace_back([&, thread] {
            for (int i = 0; i < 100; ++i) {
                window.OnMutations("instance", {Mutation(thread * 100 + i)});
            }
        });
    }
    for (auto &writer : writers) {
        writer.join();
    }
    const auto batch = window.ReadAfter("instance", 0, 0, 4096, 4u << 20);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
    ASSERT_EQ(400, batch.records.size());
    for (size_t i = 0; i < batch.records.size(); ++i) {
        EXPECT_EQ(i + 1, batch.records[i]->sequence);
    }
}

TEST(MetadataReplicationTest, InvalidArgumentsAndStopDoNotInventProgress) {
    MetadataReplicationBuffer window;
    EXPECT_EQ(EC_BADARGS, window.RegisterInstance("different", Origin()));
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin()));
    EXPECT_EQ(MetadataReplicationReadStatus::kInvalidArgument, window.ReadAfter("instance", 1, 0, 1, 1024).status);
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, window.ReadAfter("instance", 0, 1, 1, 1024).status);
    window.OnMutations("instance", {Mutation(1)});
    EXPECT_EQ(MetadataReplicationReadStatus::kInvalidArgument, window.ReadAfter("instance", 0, 0, 1, 1).status);
    window.Stop();
    window.OnMutations("instance", {Mutation(2)});
    EXPECT_FALSE(window.Stats().active);
    EXPECT_EQ(0, window.Stats().buffered_records);
    EXPECT_EQ(MetadataReplicationReadStatus::kInactive, window.ReadAfter("instance", 0, 0, 1, 1024).status);
    EXPECT_EQ(EC_ERROR, window.RegisterInstance("instance", Origin()));
}

KeyType KeyForLane(uint32_t lane, uint32_t lane_count) {
    KeyType key = 0;
    while (HashKey(key) % lane_count != lane) {
        ++key;
    }
    return key;
}

TEST(MetadataReplicationTest, ShortSlowPrefixIsCheaperThanLongHealthyInFlightBatch) {
    for (const uint32_t lagging : {1u, 64u}) {
        MetadataReplicationBuffer::Options options;
        options.consumer_slots = 2;
        options.max_records = 3;
        MetadataReplicationBuffer window(options);
        ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 128)));
        const auto fast = window.RegisterConsumer("instance", lagging, 0, 0);
        const auto slow = window.RegisterConsumer("instance", lagging, 1, 0);
        const auto in_flight = window.RegisterConsumer("instance", 0, 0, 0);
        ASSERT_NE(0u, window.RegisterConsumer("instance", 0, 1, 0));
        const auto key = KeyForLane(lagging, 128);
        const auto other = KeyForLane(0, 128);
        window.OnMutations("instance", {Mutation(other), Mutation(other), Mutation(key)});
        ASSERT_EQ(2u, window.ReadForConsumer("instance", 0, 0, in_flight, 2, 4096).records.size());
        ASSERT_EQ(1u, window.ReadForConsumer("instance", lagging, 0, fast, 1, 4096).records.size());
        ASSERT_TRUE(window.AcknowledgeConsumer("instance", lagging, 0, fast, 1));

        window.OnMutations("instance", {Mutation(key)});
        EXPECT_TRUE(window.AcknowledgeConsumer("instance", 0, 0, in_flight, 2));
        EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap,
                  window.ReadForConsumer("instance", lagging, 1, slow, 1, 4096).status);
        const auto next = window.ReadForConsumer("instance", lagging, 0, fast, 1, 4096);
        ASSERT_EQ(1u, next.records.size());
        EXPECT_EQ(2u, next.records.front()->sequence);
        EXPECT_FALSE(window.Stats().capture_failed);
        EXPECT_LE(window.Stats().buffered_records, options.max_records);
    }
}

TEST(MetadataReplicationTest, ReclaimMultipleSlowPrefixesBeforeRevokingInFlightConsumers) {
    MetadataReplicationBuffer::Options options;
    options.consumer_slots = 3;
    options.max_records = 4;
    MetadataReplicationBuffer window(options);
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 4)));
    const auto healthy = window.RegisterConsumer("instance", 0, 0, 0);
    const auto first = KeyForLane(0, 4);
    window.OnMutations("instance", {Mutation(first), Mutation(first)});
    ASSERT_EQ(2u, window.ReadForConsumer("instance", 0, 0, healthy, 2, 4096).records.size());
    for (const uint32_t lane : {1u, 2u}) {
        const auto fast = window.RegisterConsumer("instance", lane, 0, 0);
        ASSERT_NE(0u, window.RegisterConsumer("instance", lane, 1, 0));
        window.OnMutations("instance", {Mutation(KeyForLane(lane, 4))});
        ASSERT_EQ(1u, window.ReadForConsumer("instance", lane, 0, fast, 1, 4096).records.size());
        ASSERT_TRUE(window.AcknowledgeConsumer("instance", lane, 0, fast, 1));
    }
    window.OnMutations("instance", {Mutation(first), Mutation(first)});
    EXPECT_TRUE(window.AcknowledgeConsumer("instance", 0, 0, healthy, 2));
    EXPECT_EQ(2u, window.ReadForConsumer("instance", 0, 0, healthy, 2, 4096).records.size());
    EXPECT_FALSE(window.Stats().capture_failed);
    EXPECT_LE(window.Stats().buffered_records, options.max_records);
}

TEST(MetadataReplicationTest, SparseActiveStripesRetainComparablePrefixesUnderSteadyTraffic) {
    constexpr uint32_t lanes = 16;
    constexpr size_t depth = 32;
    MetadataReplicationBuffer window({lanes * depth, 16u << 20});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", lanes)));
    // A single instance only occupies 16 of the 64 stripes. Empty stripes
    // must not give their next neighbor extra turns as the eviction victim.
    for (size_t round = 0; round < depth + 4; ++round) {
        for (uint32_t lane = 0; lane < lanes; ++lane) {
            window.OnMutations("instance", {Mutation(KeyForLane(lane, lanes))});
        }
    }
    const auto stats = window.Stats("instance");
    ASSERT_EQ(lanes * depth, stats.buffered_records);
    ASSERT_EQ(lanes, stats.lanes.size());
    for (const auto &lane : stats.lanes) {
        EXPECT_EQ(depth, lane.buffered_records) << lane.lane_id;
        EXPECT_EQ(5u, lane.first_available_sequence) << lane.lane_id;
    }
}

TEST(MetadataReplicationTest, OversizedRecordRetiresOnlyItsLaneWithinASharedStripe) {
    MetadataReplicationBuffer window({10, 8192, 1, 1024});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 128)));
    const auto a = KeyForLane(0, 128), b = KeyForLane(64, 128);
    window.OnMutations("instance", {Mutation(a), Mutation(b), Mutation(a, std::string(1024, 'x')), Mutation(b)});
    EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap, window.ReadAfter("instance", 0, 1, 10, 1024).status);
    const auto other = window.ReadAfter("instance", 64, 0, 10, 1024);
    ASSERT_EQ(2, other.records.size());
    EXPECT_EQ(1, other.records[0]->sequence);
    EXPECT_EQ(2, other.records[1]->sequence);
    EXPECT_EQ(2, window.Stats().buffered_records);
}

TEST(MetadataReplicationTest, OneStripeBatchKeepsCollidingLaneSequencesIndependent) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 128)));
    const auto a = KeyForLane(0, 128), b = KeyForLane(64, 128);
    window.OnMutations("instance", {Mutation(a, "a1"), Mutation(b, "b1"), Mutation(a, "a2"), Mutation(b, "b2")});
    for (const auto lane : {0u, 64u}) {
        const auto batch = window.ReadAfter("instance", lane, 0, 10, 1u << 20);
        ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
        ASSERT_EQ(2, batch.records.size());
        EXPECT_EQ(1, batch.records[0]->sequence);
        EXPECT_EQ(2, batch.records[1]->sequence);
    }
    EXPECT_TRUE(window.Acknowledge("instance", 0, 2));
    EXPECT_EQ(2, window.Stats().buffered_records);
    EXPECT_TRUE(window.Acknowledge("instance", 64, 2));
    EXPECT_EQ(0, window.Stats().buffered_records);
}

TEST(MetadataReplicationTest, ConcurrentStripedPublicationAndAcknowledgmentRespectOneGlobalBudget) {
    constexpr size_t max_records = 128, max_bytes = 64u << 10;
    constexpr uint32_t lane_count = 128;
    MetadataReplicationBuffer window({max_records, max_bytes});
    ASSERT_EQ(EC_OK, window.RegisterInstance("a", Origin("a", lane_count)));
    ASSERT_EQ(EC_OK, window.RegisterInstance("b", Origin("b", lane_count)));
    std::atomic<bool> stopped{false};
    std::atomic<size_t> violations{0};
    std::thread monitor([&] {
        while (!stopped.load()) {
            const auto stats = window.Stats();
            if (stats.buffered_records > max_records || stats.buffered_bytes > max_bytes) {
                ++violations;
            }
            std::this_thread::yield();
        }
    });
    std::vector<std::thread> writers;
    for (uint32_t writer = 0; writer < 8; ++writer) {
        writers.emplace_back([&, writer] {
            const std::string instance = writer % 2 ? "a" : "b";
            const uint32_t lane = writer < 4 ? writer : writer + 60;
            const auto key = KeyForLane(lane, lane_count);
            for (size_t batch = 0; batch < 100; ++batch) {
                std::vector<MetadataMutation> mutations;
                for (size_t i = 0; i < 32; ++i) {
                    mutations.push_back(Mutation(key, std::string(128, 'x')));
                }
                window.OnMutations(instance, std::move(mutations));
                const auto stats = window.Stats(instance);
                if (stats.buffered_records > max_records || stats.buffered_bytes > max_bytes) {
                    ++violations;
                }
                if (stats.capture_failed || stats.lanes[lane].published_sequence != (batch + 1) * 32 ||
                    !window.Acknowledge(instance, lane, (batch + 1) * 32)) {
                    ++violations;
                    break;
                }
            }
        });
    }
    for (auto &writer : writers) {
        writer.join();
    }
    stopped.store(true);
    monitor.join();
    EXPECT_EQ(0, violations.load());
    EXPECT_EQ(0, window.Stats().buffered_records);
    EXPECT_EQ(0, window.Stats().buffered_bytes);
}

TEST(MetadataReplicationTest, ConcurrentUnpressuredStripesKeepIndependentContiguousSequences) {
    MetadataReplicationBuffer window({4096, 4u << 20});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 128)));
    std::vector<std::thread> writers;
    for (uint32_t lane = 0; lane < 8; ++lane) {
        writers.emplace_back([&, lane] {
            const auto key = KeyForLane(lane, 128);
            for (size_t batch = 0; batch < 4; ++batch) {
                std::vector<MetadataMutation> mutations;
                for (size_t i = 0; i < 100; ++i) {
                    mutations.push_back(Mutation(key));
                }
                window.OnMutations("instance", std::move(mutations));
            }
        });
    }
    for (auto &writer : writers) {
        writer.join();
    }
    EXPECT_FALSE(window.Stats().capture_failed);
    EXPECT_EQ(3200, window.Stats().buffered_records);
    for (uint32_t lane = 0; lane < 8; ++lane) {
        const auto batch = window.ReadAfter("instance", lane, 0, 1000, 4u << 20);
        ASSERT_EQ(MetadataReplicationReadStatus::kBatch, batch.status);
        ASSERT_EQ(400, batch.records.size());
        for (size_t i = 0; i < batch.records.size(); ++i) {
            EXPECT_EQ(i + 1, batch.records[i]->sequence);
        }
    }
}

TEST(MetadataReplicationTest, SaturatedPublicationCompletesAndStopReturnsAllReservations) {
    MetadataReplicationBuffer window({2, 4096});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 128)));
    std::vector<std::future<void>> writers;
    for (uint32_t lane = 0; lane < 8; ++lane) {
        writers.emplace_back(std::async(std::launch::async, [&, lane] {
            std::vector<MetadataMutation> mutations;
            for (size_t i = 0; i < 100; ++i) {
                mutations.push_back(Mutation(KeyForLane(lane, 128)));
            }
            window.OnMutations("instance", std::move(mutations));
        }));
    }
    bool completed = true;
    for (auto &writer : writers) {
        completed = writer.wait_for(std::chrono::seconds(5)) == std::future_status::ready && completed;
    }
    if (completed) {
        const auto stats = window.Stats("instance");
        EXPECT_FALSE(stats.capture_failed);
        EXPECT_EQ(2, window.Stats().buffered_records);
        for (uint32_t lane = 0; lane < 8; ++lane) {
            EXPECT_EQ(100, stats.lanes[lane].published_sequence);
            EXPECT_EQ(MetadataReplicationReadStatus::kNeedsBootstrap,
                      window.ReadAfter("instance", lane, 0, 2, 4096).status);
            EXPECT_EQ(MetadataReplicationReadStatus::kWait, window.ReadAfter("instance", lane, 100, 2, 4096).status);
        }
    }
    window.Stop();
    for (auto &writer : writers) {
        writer.get();
    }
    EXPECT_TRUE(completed);
    EXPECT_EQ(0, window.Stats().buffered_records);
    EXPECT_EQ(0, window.Stats().buffered_bytes);
}

TEST(MetadataReplicationTest, UnregisterAndReregisterKeepDelayedNotificationsBoundToTheirOrigin) {
    MetadataReplicationBuffer window;
    auto old = Origin();
    auto replacement = old;
    replacement.history_id = "replacement-history";
    replacement.instance_generation = "replacement-generation";
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", old));
    std::promise<void> entered, release;
    auto entered_future = entered.get_future();
    const auto released = release.get_future().share();
    std::atomic<size_t> old_notices{0}, new_notices{0};
    window.SetWakeCallback([&](const MetadataReplicationOrigin &origin, uint32_t lane) {
        if (origin.history_id == old.history_id) {
            entered.set_value();
            released.wait();
            ++old_notices;
        } else {
            EXPECT_EQ(replacement.instance_generation, origin.instance_generation);
            ++new_notices;
        }
        EXPECT_EQ(0, lane);
    });
    auto writer = std::async(std::launch::async, [&] { window.OnMutations("instance", {Mutation(1, "old")}); });
    const auto ready = entered_future.wait_for(std::chrono::seconds(5));
    if (ready != std::future_status::ready) {
        release.set_value();
        ASSERT_EQ(std::future_status::ready, ready);
    }
    window.UnregisterInstance("instance");
    const auto registered = window.RegisterInstance("instance", replacement);
    if (registered != EC_OK) {
        release.set_value();
        writer.get();
        ASSERT_EQ(EC_OK, registered);
    }
    window.OnMutations("instance", {Mutation(2, "new")});
    release.set_value();
    writer.get();
    EXPECT_EQ(1, old_notices.load());
    EXPECT_EQ(1, new_notices.load());
    EXPECT_FALSE(window.Stats("instance").capture_failed);
    const auto current = window.ReadAfter("instance", 0, 0, 10, 1u << 20);
    ASSERT_EQ(MetadataReplicationReadStatus::kBatch, current.status);
    ASSERT_EQ(1, current.records.size());
    EXPECT_EQ(replacement.history_id, current.origin.history_id);
    EXPECT_EQ(1, current.records[0]->sequence);
    EXPECT_EQ("new", current.records[0]->mutation.Fields().at("BP#property"));
}

TEST(MetadataReplicationTest, FailureAndUnregisterReturnBudgetsAcrossAllStripes) {
    MetadataReplicationBuffer window;
    ASSERT_EQ(EC_OK, window.RegisterInstance("a", Origin("a", 128)));
    ASSERT_EQ(EC_OK, window.RegisterInstance("b", Origin("b", 128)));
    for (uint32_t lane = 0; lane < 128; ++lane) {
        const auto key = KeyForLane(lane, 128);
        window.OnMutations("a", {Mutation(key)});
        window.OnMutations("b", {Mutation(key)});
    }
    EXPECT_EQ(256, window.Stats().buffered_records);
    window.OnCaptureFailure("a");
    EXPECT_EQ(128, window.Stats().buffered_records);
    EXPECT_TRUE(window.Stats("a").capture_failed);
    EXPECT_FALSE(window.Stats("b").capture_failed);
    window.UnregisterInstance("b");
    EXPECT_EQ(0, window.Stats().buffered_records);
    EXPECT_EQ(0, window.Stats().buffered_bytes);
}

TEST(MetadataReplicationTest, ConcurrentStopDoesNotLeaveReservedBudgetOrPublishAfterReturn) {
    MetadataReplicationBuffer window({1024, 1u << 20});
    ASSERT_EQ(EC_OK, window.RegisterInstance("instance", Origin("instance", 128)));
    std::atomic<bool> stop{false};
    std::atomic<size_t> publications{0};
    std::vector<std::thread> writers;
    for (uint32_t lane = 0; lane < 4; ++lane) {
        writers.emplace_back([&, lane] {
            const auto key = KeyForLane(lane, 128);
            while (!stop.load()) {
                window.OnMutations("instance", {Mutation(key)});
                ++publications;
            }
        });
    }
    while (publications.load() < 20) {
        std::this_thread::yield();
    }
    window.Stop();
    stop.store(true);
    for (auto &writer : writers) {
        writer.join();
    }
    EXPECT_FALSE(window.Stats().active);
    EXPECT_EQ(0, window.Stats().buffered_records);
    EXPECT_EQ(0, window.Stats().buffered_bytes);
    EXPECT_FALSE(window.Acknowledge("instance", 0, 1));
}

} // namespace
} // namespace kv_cache_manager
