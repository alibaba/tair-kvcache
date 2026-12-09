#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <zstd.h>

#include "google/protobuf/util/delimited_message_util.h"
#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/event/base_event.h"
#include "kv_cache_manager/event/binary_event_writer.h"
#include "kv_cache_manager/event/spec_events/cache_reclaim_event.h"
#include "kv_cache_manager/event/spec_events/migration_event.h"
#include "kv_cache_manager/event/spec_events/optimizer_event.h"
#include "kv_cache_manager/event/spec_events/optimizer_query_hit_event.h"

namespace kv_cache_manager {

namespace {

std::vector<bool> DecodeBitset(const proto::event::BitsetMask &bs) {
    std::vector<bool> out(bs.bit_count(), false);
    const std::string &bits = bs.packed_bits();
    for (uint32_t i = 0; i < bs.bit_count(); ++i) {
        const size_t byte_idx = i >> 3;
        if (byte_idx < bits.size()) {
            out[i] = ((static_cast<unsigned char>(bits[byte_idx]) >> (i & 7)) & 1u) != 0;
        }
    }
    return out;
}

} // namespace

class BinaryEventWriterTest : public TESTBASE {
protected:
    void SetUp() override {
        test_dir_ = GetPrivateTestRuntimeDataPath() + "/binary_event_writer_test";
        std::filesystem::remove_all(test_dir_);
        std::filesystem::create_directories(test_dir_);
    }

    void TearDown() override { std::filesystem::remove_all(test_dir_); }

    std::string test_dir_;
};

TEST_F(BinaryEventWriterTest, TestAllEventTypesRoundTrip) {
    const std::string path = test_dir_ + "/all_events.pb.zst";
    RotatingBinaryEventWriter writer;
    RotatingBinaryEventWriter::Options opts;
    opts.file_path = path;
    ASSERT_TRUE(writer.Init(opts));

    std::vector<std::shared_ptr<BaseEvent>> events;

    // 1. CacheGetEvent (offset mask)
    {
        auto ev = std::make_shared<CacheGetEvent>("inst_a");
        ev->SetEventTriggerTimeUs(1700000000000001LL);
        ev->set_trace_id("trace_get_1");
        ev->set_input_token_len(1024);
        ev->set_block_size(64);
        ev->SetAddtionalArgs(
            "prefix_match", {INT64_MIN, -1, 0, 42, INT64_MAX}, {10, 20, 30}, BlockMaskOffset(3), -1, {"tp0", "tp1"});
        events.push_back(ev);
    }

    // 2. StartWriteCacheEvent (bitset mask)
    {
        auto ev = std::make_shared<StartWriteCacheEvent>("inst_a");
        ev->SetEventTriggerTimeUs(1700000000000002LL);
        ev->SetAddtionalArgs("ws_123",
                             {100, -200, 300},
                             {},
                             BlockMaskVector{true, false, true, true, false, false, false, false, true},
                             {"grp0"},
                             1800);
        events.push_back(ev);
    }

    // 3. FinishWriteCacheEvent (offset = 0 must distinguish from empty bitset)
    {
        auto ev = std::make_shared<FinishWriteCacheEvent>("inst_a");
        ev->SetEventTriggerTimeUs(1700000000000003LL);
        ev->SetAddtionalArgs("ws_123", BlockMaskOffset(0));
        events.push_back(ev);
    }

    // 4. FinishWriteCacheEvent (empty bitset vector)
    {
        auto ev = std::make_shared<FinishWriteCacheEvent>("inst_a");
        ev->SetEventTriggerTimeUs(1700000000000004LL);
        ev->SetAddtionalArgs("ws_456", BlockMaskVector{});
        events.push_back(ev);
    }

    // 5. CacheReclaimSubmitEvent
    {
        auto ev = std::make_shared<CacheReclaimSubmitEvent>("inst_b");
        ev->SetEventTriggerTimeUs(1700000000000005LL);
        ev->SetAdditionalArgs({11, -22}, {{"hf3fs://a/1", "hf3fs://a/2"}, {"pace://b/3"}}, 5000);
        events.push_back(ev);
    }

    // 6-10. Migration events
    {
        auto ev = std::make_shared<MigrationSubmittedEvent>("inst_m");
        ev->SetEventTriggerTimeUs(1700000000000006LL);
        ev->SetAdditionalArgs(999999999999LL, "src_s", "dst_s", "mig_trace");
        events.push_back(ev);
    }
    {
        auto ev = std::make_shared<MigrationCompletedEvent>("inst_m");
        ev->SetEventTriggerTimeUs(1700000000000007LL);
        ev->SetAdditionalArgs(999999999999LL, "src_s", "dst_s", 123, 65536, false, "timeout");
        events.push_back(ev);
    }
    {
        auto ev = std::make_shared<MigrationMarkAddEvent>("inst_m");
        ev->SetEventTriggerTimeUs(1700000000000008LL);
        ev->SetAdditionalArgs(111LL, "dst_s");
        events.push_back(ev);
    }
    {
        auto ev = std::make_shared<MigrationMarkConsumedEvent>("inst_m");
        ev->SetEventTriggerTimeUs(1700000000000009LL);
        ev->SetAdditionalArgs(222LL, "dst_s");
        events.push_back(ev);
    }
    {
        auto ev = std::make_shared<MigrationMarkExpiredEvent>("inst_m");
        ev->SetEventTriggerTimeUs(1700000000000010LL);
        ev->SetAdditionalArgs(333LL, "dst_s");
        events.push_back(ev);
    }

    // 11. OptimizerQueryHitEvent
    {
        auto ev = std::make_shared<OptimizerQueryHitEvent>("inst_opt");
        ev->SetEventTriggerTimeUs(1700000000000011LL);
        ev->SetAdditionalArgs("opt_trace", 1700000000000011000LL, 2048, 32);
        ev->AddCapacityResult(128.0, 24, 0.75, 500);
        ev->AddCapacityResult(256.0, 32, 1.0, 800);
        ev->SetTheoreticalResult(32, 1.0, 1000);
        events.push_back(ev);
    }

    // 12. Generic BaseEvent fallback (with include_event_id=true)
    auto generic_ev = std::make_shared<BaseEvent>("custom_src", "custom_comp", "CustomType");
    generic_ev->SetEventTriggerTimeUs(1700000000000012LL);

    proto::event::EventRecord rec;
    for (const auto &ev : events) {
        rec.Clear();
        ev->FillProto(&rec, /*include_event_id=*/false);
        ASSERT_TRUE(writer.Write(rec));
    }
    rec.Clear();
    generic_ev->FillProto(&rec, /*include_event_id=*/true);
    ASSERT_TRUE(writer.Write(rec));
    ASSERT_TRUE(writer.Close());

    std::vector<proto::event::EventRecord> out;
    bool truncated = false;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(path, &out, &truncated));
    EXPECT_FALSE(truncated);
    ASSERT_EQ(out.size(), events.size() + 1);

    // Verify CacheGetEvent
    EXPECT_TRUE(out[0].event_id().empty());
    EXPECT_EQ(out[0].source(), "inst_a");
    EXPECT_EQ(out[0].component(), proto::event::EVENT_COMPONENT_CACHE_MANAGER);
    EXPECT_EQ(out[0].trigger_time_us(), 1700000000000001LL);
    ASSERT_TRUE(out[0].has_cache_get());
    EXPECT_EQ(out[0].cache_get().trace_id(), "trace_get_1");
    EXPECT_EQ(out[0].cache_get().query_type(), "prefix_match");
    ASSERT_EQ(out[0].cache_get().keys_size(), 5);
    EXPECT_EQ(out[0].cache_get().keys(0), INT64_MIN);
    EXPECT_EQ(out[0].cache_get().keys(4), INT64_MAX);
    ASSERT_EQ(out[0].cache_get().tokens_size(), 3);
    EXPECT_EQ(out[0].cache_get().tokens(2), 30);
    EXPECT_EQ(out[0].cache_get().block_mask().mask_case(), proto::event::BlockMaskProto::kOffset);
    EXPECT_EQ(out[0].cache_get().block_mask().offset(), 3u);
    EXPECT_EQ(out[0].cache_get().sw_size(), -1);
    EXPECT_EQ(out[0].cache_get().input_token_len(), 1024);
    EXPECT_EQ(out[0].cache_get().block_size(), 64);

    // Verify StartWriteCacheEvent bitset
    ASSERT_TRUE(out[1].has_start_write_cache());
    EXPECT_EQ(out[1].start_write_cache().write_session_id(), "ws_123");
    EXPECT_EQ(out[1].start_write_cache().block_mask().mask_case(), proto::event::BlockMaskProto::kBitset);
    const std::vector<bool> expected_bits = {true, false, true, true, false, false, false, false, true};
    EXPECT_EQ(DecodeBitset(out[1].start_write_cache().block_mask().bitset()), expected_bits);

    // Verify FinishWriteCacheEvent offset=0 vs empty bitset
    ASSERT_TRUE(out[2].has_finish_write_cache());
    EXPECT_EQ(out[2].finish_write_cache().success_block().mask_case(), proto::event::BlockMaskProto::kOffset);
    EXPECT_EQ(out[2].finish_write_cache().success_block().offset(), 0u);
    ASSERT_TRUE(out[3].has_finish_write_cache());
    EXPECT_EQ(out[3].finish_write_cache().success_block().mask_case(), proto::event::BlockMaskProto::kBitset);
    EXPECT_EQ(out[3].finish_write_cache().success_block().bitset().bit_count(), 0u);

    // Verify CacheReclaimSubmitEvent
    ASSERT_TRUE(out[4].has_cache_reclaim_submit());
    EXPECT_EQ(out[4].component(), proto::event::EVENT_COMPONENT_CACHE_RECLAIMER);
    ASSERT_EQ(out[4].cache_reclaim_submit().location_ids_size(), 2);
    ASSERT_EQ(out[4].cache_reclaim_submit().location_ids(0).values_size(), 2);
    EXPECT_EQ(out[4].cache_reclaim_submit().location_ids(0).values(1), "hf3fs://a/2");
    EXPECT_EQ(out[4].cache_reclaim_submit().delay_us(), 5000u);

    // Verify Migration events
    ASSERT_TRUE(out[5].has_migration_submitted());
    EXPECT_EQ(out[5].migration_submitted().trace_id(), "mig_trace");
    ASSERT_TRUE(out[6].has_migration_completed());
    EXPECT_FALSE(out[6].migration_completed().success());
    EXPECT_EQ(out[6].migration_completed().fail_reason(), "timeout");
    ASSERT_TRUE(out[7].has_migration_mark_add());
    ASSERT_TRUE(out[8].has_migration_mark_consumed());
    ASSERT_TRUE(out[9].has_migration_mark_expired());
    EXPECT_EQ(out[9].migration_mark_expired().block_key(), 333LL);

    // Verify OptimizerQueryHitEvent
    ASSERT_TRUE(out[10].has_optimizer_query_hit());
    EXPECT_EQ(out[10].component(), proto::event::EVENT_COMPONENT_OPTIMIZER);
    ASSERT_EQ(out[10].optimizer_query_hit().capacity_results_size(), 2);
    EXPECT_DOUBLE_EQ(out[10].optimizer_query_hit().capacity_results(0).hit_rate(), 0.75);
    EXPECT_EQ(out[10].optimizer_query_hit().theoretical_result().max_hit_count(), 32);

    // Verify Generic BaseEvent fallback & event_id
    EXPECT_EQ(out[11].event_id(), generic_ev->event_id());
    EXPECT_EQ(out[11].component(), proto::event::EVENT_COMPONENT_UNSPECIFIED);
    EXPECT_EQ(out[11].custom_component(), "custom_comp");
    EXPECT_EQ(out[11].custom_type(), "CustomType");
}

TEST_F(BinaryEventWriterTest, TestLargeEventExceedsStreamBuffer) {
    const std::string path = test_dir_ + "/large_event.pb.zst";
    RotatingBinaryEventWriter writer;
    RotatingBinaryEventWriter::Options opts;
    opts.file_path = path;
    ASSERT_TRUE(writer.Init(opts));

    // 35,000 keys = 280 KB raw binary (>128 KB Zstd in_buf and >200 KB alog limit)
    std::vector<int64_t> keys(35000);
    for (size_t i = 0; i < keys.size(); ++i) {
        keys[i] = static_cast<int64_t>(i * 11400714819323198485ULL);
    }
    CacheGetEvent ev("inst_large");
    ev.SetEventTriggerTimeUs(123456);
    ev.SetAddtionalArgs("prefix_match", keys, {}, BlockMaskOffset(0), -1, {"tp0"});

    proto::event::EventRecord rec;
    ev.FillProto(&rec, false);
    ASSERT_TRUE(writer.Write(rec));
    ASSERT_TRUE(writer.Close());

    std::vector<proto::event::EventRecord> out;
    bool truncated = false;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(path, &out, &truncated));
    EXPECT_FALSE(truncated);
    ASSERT_EQ(out.size(), 1u);
    ASSERT_EQ(out[0].cache_get().keys_size(), static_cast<int>(keys.size()));
    EXPECT_EQ(out[0].cache_get().keys(0), keys[0]);
    EXPECT_EQ(out[0].cache_get().keys(34999), keys[34999]);
}

TEST_F(BinaryEventWriterTest, TestRotationAndMaxKeepCleanup) {
    const std::string path = test_dir_ + "/event_publisher.pb.zst";
    RotatingBinaryEventWriter writer;
    RotatingBinaryEventWriter::Options opts;
    opts.file_path = path;
    opts.max_file_size_bytes = 2048;
    opts.max_keep_count = 4;
    opts.flush_threshold_bytes = 512;
    ASSERT_TRUE(writer.Init(opts));

    std::mt19937_64 rng(7);
    proto::event::EventRecord rec;
    for (int i = 0; i < 60; ++i) {
        std::vector<int64_t> keys(80);
        for (auto &k : keys) {
            k = static_cast<int64_t>(rng());
        }
        CacheGetEvent ev("inst_rot");
        ev.SetEventTriggerTimeUs(1000 + i);
        ev.SetAddtionalArgs("prefix_match", keys, {}, BlockMaskOffset(0), -1, {});
        rec.Clear();
        ev.FillProto(&rec, false);
        ASSERT_TRUE(writer.Write(rec));
    }
    ASSERT_TRUE(writer.Close());

    EXPECT_GE(writer.rotation_count(), 5u);

    std::vector<std::filesystem::path> files;
    for (const auto &entry : std::filesystem::directory_iterator(test_dir_)) {
        if (entry.is_regular_file()) {
            files.push_back(entry.path());
        }
    }
    EXPECT_LE(files.size(), 4u);
    EXPECT_GE(files.size(), 2u);

    size_t decoded_total = 0;
    for (const auto &f : files) {
        std::vector<proto::event::EventRecord> out;
        bool truncated = false;
        ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(f.string(), &out, &truncated)) << f;
        EXPECT_FALSE(truncated) << f;
        decoded_total += out.size();
    }
    EXPECT_GT(decoded_total, 0u);
}

TEST_F(BinaryEventWriterTest, TestCrashRecoveryAfterFlush) {
    const std::string path = test_dir_ + "/crashed.pb.zst";

    // Write 20 records, Flush() (ZSTD_e_flush), then close FILE* WITHOUT calling Finish().
    FILE *fp = std::fopen(path.c_str(), "wb");
    ASSERT_NE(fp, nullptr);
    ZSTD_CCtx *cctx = ZSTD_createCCtx();
    ASSERT_NE(cctx, nullptr);
    ASSERT_FALSE(ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1)));
    {
        ZstdZeroCopyOutputStream out_stream(fp, cctx);
        for (int i = 0; i < 20; ++i) {
            FinishWriteCacheEvent ev("inst_crash");
            ev.SetEventTriggerTimeUs(5000 + i);
            ev.SetAddtionalArgs("session_" + std::to_string(i), BlockMaskOffset(i));
            proto::event::EventRecord rec;
            ev.FillProto(&rec, false);
            ASSERT_TRUE(google::protobuf::util::SerializeDelimitedToZeroCopyStream(rec, &out_stream));
        }
        ASSERT_TRUE(out_stream.Flush());
        // Intentionally omit Finish() to simulate sudden process crash (SIGKILL).
    }
    EXPECT_EQ(0, std::fclose(fp));
    EXPECT_FALSE(ZSTD_isError(ZSTD_freeCCtx(cctx)));

    std::vector<proto::event::EventRecord> out;
    bool truncated = false;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(path, &out, &truncated));
    EXPECT_TRUE(truncated);
    ASSERT_EQ(out.size(), 20u);
    EXPECT_EQ(out[0].finish_write_cache().write_session_id(), "session_0");
    EXPECT_EQ(out[19].finish_write_cache().write_session_id(), "session_19");
}

TEST_F(BinaryEventWriterTest, TestCrashTruncatedFileDrainsLargeFlushedOutput) {
    // Flush over 300 KiB without Finish() so pending output spans multiple decompression buffers.
    const std::string path = test_dir_ + "/crash_large_flushed.pb.zst";
    FILE *fp = std::fopen(path.c_str(), "wb");
    ASSERT_NE(fp, nullptr);
    ZSTD_CCtx *cctx = ZSTD_createCCtx();
    ASSERT_NE(cctx, nullptr);
    ASSERT_FALSE(ZSTD_isError(ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, 1)));

    constexpr int kRecordCount = 500;
    const std::string repeated_payload(700, 'A');
    {
        ZstdZeroCopyOutputStream out_stream(fp, cctx);
        for (int i = 0; i < kRecordCount; ++i) {
            FinishWriteCacheEvent ev("inst_large_crash");
            ev.SetEventTriggerTimeUs(9000 + i);
            ev.SetAddtionalArgs(repeated_payload + "_" + std::to_string(i), BlockMaskOffset(i));
            proto::event::EventRecord rec;
            ev.FillProto(&rec, false);
            ASSERT_TRUE(google::protobuf::util::SerializeDelimitedToZeroCopyStream(rec, &out_stream));
        }
        ASSERT_TRUE(out_stream.Flush());
        // Intentionally omit Finish() to simulate sudden crash.
    }
    EXPECT_EQ(0, std::fclose(fp));
    EXPECT_FALSE(ZSTD_isError(ZSTD_freeCCtx(cctx)));

    std::vector<proto::event::EventRecord> out;
    bool truncated = false;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(path, &out, &truncated));
    EXPECT_TRUE(truncated);
    ASSERT_EQ(out.size(), static_cast<size_t>(kRecordCount));
    EXPECT_EQ(out.front().trigger_time_us(), 9000);
    EXPECT_EQ(out.back().trigger_time_us(), 9000 + kRecordCount - 1);
}

TEST_F(BinaryEventWriterTest, TestStartupRotatesPreExistingNonEmptyFile) {
    const std::string path = test_dir_ + "/event_publisher.pb.zst";
    {
        RotatingBinaryEventWriter writer;
        RotatingBinaryEventWriter::Options opts;
        opts.file_path = path;
        ASSERT_TRUE(writer.Init(opts));
        FinishWriteCacheEvent ev("inst_old");
        ev.SetAddtionalArgs("old_sess", BlockMaskOffset(1));
        proto::event::EventRecord rec;
        ev.FillProto(&rec, false);
        ASSERT_TRUE(writer.Write(rec));
        ASSERT_TRUE(writer.Close());
    }
    {
        RotatingBinaryEventWriter writer;
        RotatingBinaryEventWriter::Options opts;
        opts.file_path = path;
        ASSERT_TRUE(writer.Init(opts));
        FinishWriteCacheEvent ev("inst_new");
        ev.SetAddtionalArgs("new_sess", BlockMaskOffset(2));
        proto::event::EventRecord rec;
        ev.FillProto(&rec, false);
        ASSERT_TRUE(writer.Write(rec));
        ASSERT_TRUE(writer.Close());
    }

    size_t file_count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(test_dir_)) {
        if (entry.is_regular_file()) {
            ++file_count;
        }
    }
    EXPECT_EQ(file_count, 2u);

    std::vector<proto::event::EventRecord> active_records;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(path, &active_records, nullptr));
    ASSERT_EQ(active_records.size(), 1u);
    EXPECT_EQ(active_records[0].source(), "inst_new");
}

TEST_F(BinaryEventWriterTest, TestWriteFailureAutoReopenRecovery) {
    const std::string path = test_dir_ + "/recover.pb.zst";
    RotatingBinaryEventWriter writer;
    RotatingBinaryEventWriter::Options opts;
    opts.file_path = path;
    opts.reopen_cooldown_ms = 20;
    ASSERT_TRUE(writer.Init(opts));

    FinishWriteCacheEvent ev1("inst_before_err");
    ev1.SetAddtionalArgs("s1", BlockMaskOffset(1));
    proto::event::EventRecord rec;
    ev1.FillProto(&rec, false);
    ASSERT_TRUE(writer.Write(rec));
    ASSERT_TRUE(writer.Flush());

    // Simulate a write error (e.g., temporary ENOSPC) on the active output stream.
    writer.stream_->has_error_ = true;

    FinishWriteCacheEvent ev_drop("inst_dropped");
    ev_drop.SetAddtionalArgs("s_drop", BlockMaskOffset(2));
    rec.Clear();
    ev_drop.FillProto(&rec, false);
    EXPECT_FALSE(writer.Write(rec));
    EXPECT_TRUE(writer.needs_reopen_);

    // Immediately retrying within cooldown must stay suppressed without thrashing.
    EXPECT_FALSE(writer.Write(rec));

    // After cooldown elapses, writer rotates aside the broken file and recovers automatically.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    FinishWriteCacheEvent ev_after("inst_recovered");
    ev_after.SetAddtionalArgs("s_ok", BlockMaskOffset(3));
    rec.Clear();
    ev_after.FillProto(&rec, false);
    ASSERT_TRUE(writer.Write(rec));
    EXPECT_FALSE(writer.needs_reopen_);
    ASSERT_TRUE(writer.Close());

    std::vector<proto::event::EventRecord> active_records;
    bool truncated = false;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(path, &active_records, &truncated));
    EXPECT_FALSE(truncated);
    ASSERT_EQ(active_records.size(), 1u);
    EXPECT_EQ(active_records[0].source(), "inst_recovered");
}

TEST_F(BinaryEventWriterTest, TestRotationStopsOnFinishFailure) {
    RotatingBinaryEventWriter writer;
    RotatingBinaryEventWriter::Options opts;
    opts.file_path = test_dir_ + "/finish_failure.pb.zst";
    ASSERT_TRUE(writer.Init(opts));

    writer.stream_->has_error_ = true;
    EXPECT_FALSE(writer.RotateActiveFile());
    EXPECT_TRUE(writer.needs_reopen_);
    EXPECT_EQ(0u, writer.rotation_count());
    EXPECT_FALSE(writer.Close());
}

TEST_F(BinaryEventWriterTest, TestRotationFailureEntersRecoveryMode) {
    namespace fs = std::filesystem;
    const std::string sub_dir = test_dir_ + "/rot_recover_dir";
    const std::string path = sub_dir + "/event_publisher.pb.zst";
    RotatingBinaryEventWriter writer;
    RotatingBinaryEventWriter::Options opts;
    opts.file_path = path;
    opts.max_file_size_bytes = 64;
    opts.flush_threshold_bytes = 1;
    opts.reopen_cooldown_ms = 20;
    ASSERT_TRUE(writer.Init(opts));

    // Write enough bytes to stay below rotation or trigger first write cleanly, then replace parent dir
    // with a regular file so the next size-triggered rotation fails both rename and OpenActiveFile.
    CacheGetEvent ev("inst_rot");
    ev.SetAddtionalArgs("prefix_match", {1, 2, 3, 4, 5, 6, 7, 8}, {}, BlockMaskOffset(0), -1, {"tp0"});
    proto::event::EventRecord rec;
    ev.FillProto(&rec, false);

    // Block directory before triggering rotation.
    ASSERT_GT(fs::remove_all(sub_dir), 0u);
    {
        std::ofstream blocker(sub_dir);
        blocker << "block";
        blocker.close();
        ASSERT_TRUE(blocker.good());
    }

    // Write flushes > 64 compressed bytes and triggers RotateActiveFile(), which must fail
    // and enter delayed recovery mode rather than leaving stream_ permanently null.
    bool saw_failure = false;
    for (int i = 0; i < 16; ++i) {
        if (!writer.Write(rec)) {
            saw_failure = true;
            break;
        }
    }
    ASSERT_TRUE(saw_failure);
    EXPECT_TRUE(writer.needs_reopen_);
    EXPECT_EQ(writer.stream_, nullptr);

    // Remove the blocker and wait past cooldown; subsequent Write() must recover cleanly.
    ASSERT_TRUE(fs::remove(sub_dir));
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    FinishWriteCacheEvent ev_ok("inst_after_rot_recover");
    ev_ok.SetAddtionalArgs("s_recovered", BlockMaskOffset(5));
    rec.Clear();
    ev_ok.FillProto(&rec, false);
    ASSERT_TRUE(writer.Write(rec));
    EXPECT_FALSE(writer.needs_reopen_);
    ASSERT_TRUE(writer.Close());

    std::vector<proto::event::EventRecord> recovered;
    bool truncated = false;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(path, &recovered, &truncated));
    EXPECT_FALSE(truncated);
    ASSERT_EQ(recovered.size(), 1u);
    EXPECT_EQ(recovered[0].source(), "inst_after_rot_recover");
}

TEST_F(BinaryEventWriterTest, TestCompressionRatioAndThroughputSmoke) {
    std::mt19937_64 rng(42);
    constexpr int kSessions = 20;
    constexpr int kBlocks = 256;
    std::vector<std::vector<int64_t>> sessions(kSessions, std::vector<int64_t>(kBlocks));
    for (auto &s : sessions) {
        for (auto &k : s) {
            k = static_cast<int64_t>(rng());
        }
    }

    std::vector<std::shared_ptr<BaseEvent>> workload;
    workload.reserve(600);
    for (int i = 0; i < 200; ++i) {
        auto keys = sessions[i % kSessions];
        // Append 32 new tail keys to simulate multi-turn prefix reuse (~87% shared).
        for (int j = 0; j < 32; ++j) {
            keys.push_back(static_cast<int64_t>(rng()));
        }
        auto get_ev = std::make_shared<CacheGetEvent>("inst_bench");
        get_ev->SetEventTriggerTimeUs(1763975741548745LL + i * 1000);
        get_ev->set_trace_id("trace_" + std::to_string(i));
        get_ev->set_block_size(64);
        get_ev->set_input_token_len(static_cast<int64_t>(keys.size()) * 64);
        get_ev->SetAddtionalArgs("prefix_match", keys, {}, BlockMaskOffset(kBlocks), -1, {"tp0"});
        workload.push_back(get_ev);

        auto start_ev = std::make_shared<StartWriteCacheEvent>("inst_bench");
        start_ev->SetEventTriggerTimeUs(1763975741548745LL + i * 1000 + 200);
        start_ev->SetAddtionalArgs("ws_" + std::to_string(i), keys, {}, BlockMaskOffset(kBlocks), {"default"}, 1800);
        workload.push_back(start_ev);

        auto fin_ev = std::make_shared<FinishWriteCacheEvent>("inst_bench");
        fin_ev->SetEventTriggerTimeUs(1763975741548745LL + i * 1000 + 500);
        fin_ev->SetAddtionalArgs("ws_" + std::to_string(i), BlockMaskOffset(32));
        workload.push_back(fin_ev);
    }

    size_t json_bytes = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto &ev : workload) {
        json_bytes += ev->ToJsonString().size() + 1;
    }
    const auto t1 = std::chrono::steady_clock::now();

    const std::string path = test_dir_ + "/bench_l1.pb.zst";
    RotatingBinaryEventWriter writer;
    RotatingBinaryEventWriter::Options opts;
    opts.file_path = path;
    opts.zstd_level = 1;
    ASSERT_TRUE(writer.Init(opts));

    proto::event::EventRecord rec;
    const auto t2 = std::chrono::steady_clock::now();
    for (const auto &ev : workload) {
        rec.Clear();
        ev->FillProto(&rec, false);
        ASSERT_TRUE(writer.Write(rec));
    }
    ASSERT_TRUE(writer.Close());
    const auto t3 = std::chrono::steady_clock::now();

    const uint64_t pb_zst_bytes = std::filesystem::file_size(path);
    ASSERT_GT(pb_zst_bytes, 0u);
    const double ratio = static_cast<double>(json_bytes) / static_cast<double>(pb_zst_bytes);
    const auto json_us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    const auto bin_us = std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count();
    std::printf("[Bench] events=%zu json=%zu B (%lld us) vs pb_zst_L1=%llu B (%lld us) => %.2fx smaller\n",
                workload.size(),
                json_bytes,
                static_cast<long long>(json_us),
                static_cast<unsigned long long>(pb_zst_bytes),
                static_cast<long long>(bin_us),
                ratio);
    EXPECT_GT(ratio, 5.0);
}

} // namespace kv_cache_manager
