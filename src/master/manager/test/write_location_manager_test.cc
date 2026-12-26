#include <atomic>
#include <condition_variable>
#include <future>
#include <mutex>

#include "src/master/common/unittest.h"
#include "src/master/manager/write_location_manager.h"

namespace kv_cache_manager {

class WriteLocationManagerTest : public TESTBASE {
public:
    using WriteLocationInfoPtr = std::unique_ptr<WriteLocationManager::WriteLocationInfo>;

    void SetUp() override {}
    void TearDown() override {}

private:
    WriteLocationManager manager_;
};

TEST_F(WriteLocationManagerTest, NoExpireLoopTest) {
    manager_.Put("session_1", {1, 2, 3}, {"id1", "id2", "id3"}, 1000, [this](WriteLocationInfoPtr info) {
        WriteLocationManager::WriteLocationInfo dummy;
        ASSERT_FALSE(this->manager_.GetAndDelete("session_1", dummy));
        ASSERT_EQ(std::vector<int64_t>({1, 2, 3}), info->keys);
        ASSERT_EQ(std::vector<std::string>({"id1", "id2", "id3"}), info->location_ids);
    });
    ASSERT_EQ(1, manager_.ExpireSize());
    manager_.Put("session_2", {11, 22, 33}, {"id11", "id22", "id33"}, 1000, [this](WriteLocationInfoPtr info) {
        WriteLocationManager::WriteLocationInfo dummy;
        ASSERT_FALSE(this->manager_.GetAndDelete("session_2", dummy));
        ASSERT_EQ(std::vector<int64_t>({11, 22, 33}), info->keys);
        ASSERT_EQ(std::vector<std::string>({"id11", "id22", "id33"}), info->location_ids);
    });
    ASSERT_EQ(2, manager_.ExpireSize());
    WriteLocationManager::WriteLocationInfo info;
    ASSERT_TRUE(manager_.GetAndDelete("session_1", info));
    ASSERT_EQ(std::vector<int64_t>({1, 2, 3}), info.keys);
    ASSERT_EQ(std::vector<std::string>({"id1", "id2", "id3"}), info.location_ids);
    ASSERT_EQ(1, manager_.ExpireSize());
}

TEST_F(WriteLocationManagerTest, ExpectedKeyCountMismatchDoesNotConsumeSession) {
    manager_.Put("session", {1, 2, 3}, {"id1", "id2", "id3"}, 1000, [](WriteLocationInfoPtr) {});
    WriteLocationManager::WriteLocationInfo info;

    EXPECT_EQ(WriteLocationManager::TakeResult::KEY_COUNT_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "", BlockMaskOffset{3}, 1, {}, info));
    EXPECT_EQ(1, manager_.ExpireSize());
    EXPECT_TRUE(manager_.HasLocationId("id1"));

    EXPECT_EQ(WriteLocationManager::TakeResult::SUCCESS,
              manager_.GetAndDeleteForFinish("session", "", BlockMaskOffset{3}, 3, {}, info));
    EXPECT_EQ((std::vector<int64_t>{1, 2, 3}), info.keys);
    EXPECT_EQ(0, manager_.ExpireSize());
    EXPECT_FALSE(manager_.HasLocationId("id1"));
    EXPECT_EQ(WriteLocationManager::TakeResult::NOT_FOUND,
              manager_.GetAndDeleteForFinish("session", "", BlockMaskOffset{3}, 3, {}, info));
}

TEST_F(WriteLocationManagerTest, ExpectedSpecNameMismatchDoesNotConsumeSession) {
    manager_.Put("session", {1, 2}, {"id1", "id2"}, {"tp0", "tp1"}, 1000, [](WriteLocationInfoPtr) {});
    WriteLocationManager::WriteLocationInfo info;

    EXPECT_EQ(WriteLocationManager::TakeResult::SPEC_NAME_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "", BlockMaskOffset{2}, 2, {"tp2"}, info));
    EXPECT_EQ(1, manager_.ExpireSize());
    EXPECT_TRUE(manager_.HasLocationId("id1"));

    EXPECT_EQ(WriteLocationManager::TakeResult::SUCCESS,
              manager_.GetAndDeleteForFinish("session", "", BlockMaskOffset{2}, 2, {"tp1"}, info));
    EXPECT_EQ((std::unordered_set<std::string>{"tp0", "tp1"}), info.location_spec_names);
    EXPECT_EQ(0, manager_.ExpireSize());
    EXPECT_FALSE(manager_.HasLocationId("id1"));
}

TEST_F(WriteLocationManagerTest, FinishValidationMismatchDoesNotConsumeSession) {
    manager_.Put(
        "session", "instance-a", {1, 2, 3}, {"id1", "id2", "id3"}, {"tp0", "tp1"}, 1000, [](WriteLocationInfoPtr) {});
    WriteLocationManager::WriteLocationInfo info;

    EXPECT_EQ(WriteLocationManager::TakeResult::INSTANCE_ID_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "instance-b", BlockMaskOffset{3}, 3, {"tp0"}, info));
    EXPECT_EQ(WriteLocationManager::TakeResult::BLOCK_MASK_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "instance-a", BlockMaskVector{true, true}, 3, {"tp0"}, info));
    EXPECT_EQ(WriteLocationManager::TakeResult::BLOCK_MASK_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "instance-a", BlockMaskOffset{4}, 3, {"tp0"}, info));
    EXPECT_EQ(WriteLocationManager::TakeResult::KEY_COUNT_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "instance-a", BlockMaskOffset{3}, 2, {"tp0"}, info));
    EXPECT_EQ(WriteLocationManager::TakeResult::SPEC_NAME_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "instance-a", BlockMaskOffset{3}, 3, {"tp-missing"}, info));
    EXPECT_EQ(1, manager_.ExpireSize());
    EXPECT_TRUE(manager_.HasLocationId("id1"));

    EXPECT_EQ(WriteLocationManager::TakeResult::SUCCESS,
              manager_.GetAndDeleteForFinish(
                  "session", "instance-a", BlockMaskVector{true, false, true}, 3, {"tp0", "tp1"}, info));
    EXPECT_EQ("instance-a", info.instance_id);
    EXPECT_EQ((std::vector<int64_t>{1, 2, 3}), info.keys);
    EXPECT_EQ(0, manager_.ExpireSize());
    EXPECT_FALSE(manager_.HasLocationId("id1"));
}

TEST_F(WriteLocationManagerTest, ExpireLoopTest) {
    manager_.Start();
    manager_.Put("session_1", {1, 2, 3}, {"id1", "id2", "id3"}, 1, [this](WriteLocationInfoPtr info) {
        WriteLocationManager::WriteLocationInfo dummy;
        ASSERT_FALSE(this->manager_.GetAndDelete("session_1", dummy));
        ASSERT_EQ(std::vector<int64_t>({1, 2, 3}), info->keys);
        ASSERT_EQ(std::vector<std::string>({"id1", "id2", "id3"}), info->location_ids);
    });
    ASSERT_EQ(1, manager_.ExpireSize());
    std::this_thread::sleep_for(std::chrono::seconds(6));
    ASSERT_EQ(0, manager_.ExpireSize());
}

TEST_F(WriteLocationManagerTest, MultiThreadTest) {
    manager_.Start();
    std::atomic_bool go = false;
    std::atomic_int count = 0;
    std::vector<std::thread> workers;
    for (int i = 0; i < 4; ++i) {
        workers.emplace_back(
            [&go, &count, this](int worker_id) {
                while (!go.load(std::memory_order_relaxed)) {
                    // busy wait
                }
                int base = worker_id * 10;
                std::vector<int64_t> keys;
                std::vector<std::string> ids;
                for (int j = 0; j < 3; ++j) {
                    keys.push_back(base + j);
                    ids.push_back("id_" + std::to_string(base + j));
                }
                std::string session_id = "session" + std::to_string(worker_id);
                this->manager_.Put(session_id,
                                   std::move(keys),
                                   std::move(ids),
                                   2,
                                   [this, keys, ids, session_id](WriteLocationInfoPtr info) {
                                       WriteLocationManager::WriteLocationInfo dummy;
                                       ASSERT_FALSE(this->manager_.GetAndDelete("session_1", dummy));
                                       ASSERT_EQ(keys, info->keys);
                                       ASSERT_EQ(ids, info->location_ids);
                                   });
                count.fetch_add(1, std::memory_order_relaxed);
                ASSERT_LE(1, this->manager_.ExpireSize());
                ASSERT_GE(4, this->manager_.ExpireSize());
                if (worker_id == 0) {
                    WriteLocationManager::WriteLocationInfo info;
                    this->manager_.GetAndDelete(session_id, info);
                    ASSERT_EQ(std::vector<int64_t>({base, base + 1, base + 2}), info.keys);
                    ASSERT_GE(3, this->manager_.ExpireSize());
                }
            },
            i);
    }
    go.store(true, std::memory_order_relaxed);
    while (count.load(std::memory_order_relaxed) < 4) {
        // busy wait
    }
    std::this_thread::sleep_for(std::chrono::seconds(10));
    ASSERT_EQ(0, manager_.ExpireSize());
    for (int i = 0; i < 4; ++i) {
        workers[i].join();
    }
}

TEST_F(WriteLocationManagerTest, DoCleanupTest) {
    // 添加几个会话
    int cleanup_called_count = 0;

    manager_.Put(
        "session_1", {1, 2, 3}, {"id1", "id2", "id3"}, 1000, [&cleanup_called_count, this](WriteLocationInfoPtr info) {
            cleanup_called_count++;
            WriteLocationManager::WriteLocationInfo dummy;
            ASSERT_FALSE(this->manager_.GetAndDelete("session_1", dummy));
            ASSERT_EQ(std::vector<int64_t>({1, 2, 3}), info->keys);
            ASSERT_EQ(std::vector<std::string>({"id1", "id2", "id3"}), info->location_ids);
        });

    manager_.Put(
        "session_2", {4, 5, 6}, {"id4", "id5", "id6"}, 1000, [&cleanup_called_count, this](WriteLocationInfoPtr info) {
            cleanup_called_count++;
            WriteLocationManager::WriteLocationInfo dummy;
            ASSERT_FALSE(this->manager_.GetAndDelete("session_2", dummy));
            ASSERT_EQ(std::vector<int64_t>({4, 5, 6}), info->keys);
            ASSERT_EQ(std::vector<std::string>({"id4", "id5", "id6"}), info->location_ids);
        });

    manager_.Put(
        "session_3", {7, 8, 9}, {"id7", "id8", "id9"}, 1000, [&cleanup_called_count, this](WriteLocationInfoPtr info) {
            cleanup_called_count++;
            WriteLocationManager::WriteLocationInfo dummy;
            ASSERT_FALSE(this->manager_.GetAndDelete("session_3", dummy));
            ASSERT_EQ(std::vector<int64_t>({7, 8, 9}), info->keys);
            ASSERT_EQ(std::vector<std::string>({"id7", "id8", "id9"}), info->location_ids);
        });

    // 验证初始状态
    ASSERT_EQ(3, manager_.ExpireSize());

    // 删除一个会话（模拟正常消费）
    WriteLocationManager::WriteLocationInfo info;
    ASSERT_TRUE(manager_.GetAndDelete("session_2", info));
    ASSERT_EQ(std::vector<int64_t>({4, 5, 6}), info.keys);
    ASSERT_EQ(std::vector<std::string>({"id4", "id5", "id6"}), info.location_ids);

    // 验证删除后的状态
    ASSERT_EQ(2, manager_.ExpireSize());

    // 执行DoCleanup
    manager_.DoCleanup();

    // 验证DoCleanup后的状态
    // session_1和session_3应该被清理，session_2应该被跳过（因为已从map中删除）
    ASSERT_EQ(2, cleanup_called_count);  // 只有session_1和session_3的回调被调用
    ASSERT_EQ(0, manager_.ExpireSize()); // 所有会话都被清理
}

TEST_F(WriteLocationManagerTest, DoCleanupEmptyTest) {
    // 测试空状态下的DoCleanup
    ASSERT_EQ(0, manager_.ExpireSize());

    // 执行DoCleanup，不应该崩溃
    manager_.DoCleanup();

    // 验证状态不变
    ASSERT_EQ(0, manager_.ExpireSize());
}

TEST_F(WriteLocationManagerTest, DoCleanupWithExpiredSessionsTest) {
    // 测试DoCleanup处理已过期会话
    int cleanup_called_count = 0;

    // 添加一个很快过期的会话
    manager_.Put(
        "session_short", {10, 11}, {"id10", "id11"}, 1, [&cleanup_called_count, this](WriteLocationInfoPtr info) {
            cleanup_called_count++;
            WriteLocationManager::WriteLocationInfo dummy;
            ASSERT_FALSE(this->manager_.GetAndDelete("session_short", dummy));
            ASSERT_EQ(std::vector<int64_t>({10, 11}), info->keys);
            ASSERT_EQ(std::vector<std::string>({"id10", "id11"}), info->location_ids);
        });

    // 添加一个长时间过期的会话
    manager_.Put(
        "session_long", {20, 21}, {"id20", "id21"}, 1000, [&cleanup_called_count, this](WriteLocationInfoPtr info) {
            cleanup_called_count++;
            WriteLocationManager::WriteLocationInfo dummy;
            ASSERT_FALSE(this->manager_.GetAndDelete("session_long", dummy));
            ASSERT_EQ(std::vector<int64_t>({20, 21}), info->keys);
            ASSERT_EQ(std::vector<std::string>({"id20", "id21"}), info->location_ids);
        });

    ASSERT_EQ(2, manager_.ExpireSize());

    // 等待短时间会话过期
    std::this_thread::sleep_for(std::chrono::seconds(2));

    // 执行DoCleanup
    manager_.DoCleanup();

    // 两个会话都应该被清理
    ASSERT_EQ(2, cleanup_called_count);
    ASSERT_EQ(0, manager_.ExpireSize());
}

TEST_F(WriteLocationManagerTest, HasLocationIdBasicTest) {
    // empty manager has no location ids
    ASSERT_FALSE(manager_.HasLocationId("id1"));

    manager_.Put("session_1", {1, 2, 3}, {"id1", "id2", "id3"}, 1000, [](WriteLocationInfoPtr) {});
    ASSERT_TRUE(manager_.HasLocationId("id1"));
    ASSERT_TRUE(manager_.HasLocationId("id2"));
    ASSERT_TRUE(manager_.HasLocationId("id3"));
    ASSERT_FALSE(manager_.HasLocationId("id4"));

    // after GetAndDelete, location ids are removed from the index
    WriteLocationManager::WriteLocationInfo info;
    ASSERT_TRUE(manager_.GetAndDelete("session_1", info));
    ASSERT_FALSE(manager_.HasLocationId("id1"));
    ASSERT_FALSE(manager_.HasLocationId("id2"));
    ASSERT_FALSE(manager_.HasLocationId("id3"));
}

TEST_F(WriteLocationManagerTest, HasLocationIdSharedAcrossSessionsTest) {
    // two sessions share the same location_id "shared"
    manager_.Put("session_1", {1}, {"shared", "only1"}, 1000, [](WriteLocationInfoPtr) {});
    manager_.Put("session_2", {2}, {"shared", "only2"}, 1000, [](WriteLocationInfoPtr) {});

    ASSERT_TRUE(manager_.HasLocationId("shared"));
    ASSERT_TRUE(manager_.HasLocationId("only1"));
    ASSERT_TRUE(manager_.HasLocationId("only2"));

    // remove session_1: "shared" still present via session_2
    WriteLocationManager::WriteLocationInfo info;
    ASSERT_TRUE(manager_.GetAndDelete("session_1", info));
    ASSERT_TRUE(manager_.HasLocationId("shared"));
    ASSERT_FALSE(manager_.HasLocationId("only1"));
    ASSERT_TRUE(manager_.HasLocationId("only2"));

    // remove session_2: "shared" now gone
    ASSERT_TRUE(manager_.GetAndDelete("session_2", info));
    ASSERT_FALSE(manager_.HasLocationId("shared"));
    ASSERT_FALSE(manager_.HasLocationId("only2"));
}

TEST_F(WriteLocationManagerTest, HasLocationIdAfterDoCleanupTest) {
    manager_.Put("session_1", {1}, {"id1"}, 1000, [](WriteLocationInfoPtr) {});
    ASSERT_TRUE(manager_.HasLocationId("id1"));

    manager_.DoCleanup();
    ASSERT_FALSE(manager_.HasLocationId("id1"));
}

TEST_F(WriteLocationManagerTest, DefaultAndCustomShardConfiguration) {
    EXPECT_EQ(WriteLocationManager::kDefaultSessionShardCount, manager_.session_shard_count());
    EXPECT_EQ(WriteLocationManager::kDefaultLocationShardCount, manager_.location_shard_count());

    // Valid reconfigure before Start(): non-power-of-2 counts round up to the next power of 2.
    ASSERT_TRUE(manager_.Configure({37, 100}));
    EXPECT_EQ(64u, manager_.session_shard_count());
    EXPECT_EQ(128u, manager_.location_shard_count());

    ASSERT_TRUE(manager_.Configure({3000, WriteLocationManager::kMaxShardCount}));
    EXPECT_EQ(4096u, manager_.session_shard_count());
    EXPECT_EQ(4096u, manager_.location_shard_count());

    ASSERT_TRUE(manager_.Configure({37, 100}));
    EXPECT_EQ(64u, manager_.session_shard_count());
    EXPECT_EQ(128u, manager_.location_shard_count());

    // Reject invalid shard counts without mutating existing configuration.
    EXPECT_FALSE(manager_.Configure({0, 100}));
    EXPECT_FALSE(manager_.Configure({37, 0}));
    EXPECT_FALSE(manager_.Configure({WriteLocationManager::kMaxShardCount + 1, 100}));
    EXPECT_FALSE(manager_.Configure({37, WriteLocationManager::kMaxShardCount + 1}));
    EXPECT_EQ(64u, manager_.session_shard_count());
    EXPECT_EQ(128u, manager_.location_shard_count());

    // Active sessions must block Configure().
    manager_.Put("s1", {1}, {"loc1"}, 1000, [](WriteLocationInfoPtr) {});
    EXPECT_FALSE(manager_.Configure({16, 32}));
    EXPECT_EQ(64u, manager_.session_shard_count());
    EXPECT_EQ(128u, manager_.location_shard_count());
    EXPECT_TRUE(manager_.HasLocationId("loc1"));
    WriteLocationManager::WriteLocationInfo out;
    ASSERT_TRUE(manager_.GetAndDelete("s1", out));
    EXPECT_FALSE(manager_.HasLocationId("loc1"));

    // Boundary shard counts {1, 1} work without rounding up.
    ASSERT_TRUE(manager_.Configure({1, 1}));
    EXPECT_EQ(1u, manager_.session_shard_count());
    EXPECT_EQ(1u, manager_.location_shard_count());
    manager_.Put("s_single", {1, 2}, {"loc_a", "loc_b"}, 1000, [](WriteLocationInfoPtr) {});
    EXPECT_TRUE(manager_.HasLocationId("loc_a"));
    ASSERT_TRUE(manager_.GetAndDelete("s_single", out));
    EXPECT_FALSE(manager_.HasLocationId("loc_a"));

    // Configure() after Start() (both while running and after Stop()) must be rejected.
    manager_.Start();
    EXPECT_FALSE(manager_.Configure({64, 256}));
    EXPECT_EQ(1u, manager_.session_shard_count());
    manager_.Stop();
    EXPECT_FALSE(manager_.Configure({64, 256}));
    EXPECT_EQ(1u, manager_.session_shard_count());
}

TEST_F(WriteLocationManagerTest, ConcurrentPutTakeAndHasLocationIdAcrossShards) {
    const std::vector<WriteLocationManager::Config> configs = {
        {WriteLocationManager::kDefaultSessionShardCount, WriteLocationManager::kDefaultLocationShardCount},
        {7, 19},
    };
    for (const auto &cfg : configs) {
        WriteLocationManager manager(cfg);
        constexpr int kThreads = 8;
        constexpr int kItersPerThread = 250;
        constexpr int kLocationsPerSession = 16;
        std::atomic_bool start{false};
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t]() {
                while (!start.load(std::memory_order_acquire)) {}
                for (int i = 0; i < kItersPerThread; ++i) {
                    std::string sid = "s_" + std::to_string(t) + "_" + std::to_string(i);
                    std::vector<int64_t> keys;
                    std::vector<std::string> locs;
                    keys.reserve(kLocationsPerSession);
                    locs.reserve(kLocationsPerSession);
                    for (int k = 0; k < kLocationsPerSession; ++k) {
                        keys.push_back(static_cast<int64_t>(t) * 100000 + i * kLocationsPerSession + k);
                        locs.push_back("loc_" + std::to_string(t) + "_" + std::to_string(i) + "_" + std::to_string(k));
                    }
                    std::string probe_loc = locs.front();
                    manager.Put(
                        sid, "inst-0", std::move(keys), std::move(locs), {"spec0"}, 1000, [](WriteLocationInfoPtr) {});
                    ASSERT_TRUE(manager.HasLocationId(probe_loc));
                    WriteLocationManager::WriteLocationInfo out;
                    ASSERT_EQ(WriteLocationManager::TakeResult::SUCCESS,
                              manager.GetAndDeleteForFinish(sid,
                                                            "inst-0",
                                                            BlockMaskOffset{kLocationsPerSession},
                                                            kLocationsPerSession,
                                                            {"spec0"},
                                                            out));
                    ASSERT_EQ(kLocationsPerSession, out.location_ids.size());
                    ASSERT_FALSE(manager.HasLocationId(probe_loc));
                }
            });
        }
        start.store(true, std::memory_order_release);
        for (auto &th : threads) {
            th.join();
        }
        EXPECT_EQ(0u, manager.ExpireSize());
    }
}

TEST_F(WriteLocationManagerTest, ConcurrentSharedLocationIdRefcountAndHasLocationId) {
    WriteLocationManager manager({16, 17});
    constexpr int kWriterThreads = 8;
    constexpr int kReaderThreads = 4;
    constexpr int kItersPerThread = 200;
    constexpr int kSharedLocCount = 8;

    // Anchor session holds one refcount on shared_loc_0 for the entire test to
    // verify concurrent add/remove on the same LocationShard never drops it.
    manager.Put("anchor", "inst-0", {0}, {"shared_loc_0"}, {"spec0"}, 1000, [](WriteLocationInfoPtr) {});
    ASSERT_TRUE(manager.HasLocationId("shared_loc_0"));

    std::atomic_bool stop_readers{false};
    std::atomic_bool anchor_missing{false};
    std::vector<std::thread> readers;
    for (int r = 0; r < kReaderThreads; ++r) {
        readers.emplace_back([&]() {
            while (!stop_readers.load(std::memory_order_acquire)) {
                if (!manager.HasLocationId("shared_loc_0")) {
                    anchor_missing.store(true, std::memory_order_release);
                }
                for (int k = 1; k < kSharedLocCount; ++k) {
                    (void)manager.HasLocationId("shared_loc_" + std::to_string(k));
                }
            }
        });
    }

    std::vector<std::thread> writers;
    for (int t = 0; t < kWriterThreads; ++t) {
        writers.emplace_back([&, t]() {
            for (int i = 0; i < kItersPerThread; ++i) {
                std::string sid = "shared_s_" + std::to_string(t) + "_" + std::to_string(i);
                std::vector<int64_t> keys;
                std::vector<std::string> locs;
                for (int k = 0; k < kSharedLocCount; ++k) {
                    keys.push_back(k);
                    locs.push_back("shared_loc_" + std::to_string(k));
                }
                manager.Put(
                    sid, "inst-0", std::move(keys), std::move(locs), {"spec0"}, 1000, [](WriteLocationInfoPtr) {});
                ASSERT_TRUE(manager.HasLocationId("shared_loc_0"));
                WriteLocationManager::WriteLocationInfo out;
                ASSERT_EQ(WriteLocationManager::TakeResult::SUCCESS,
                          manager.GetAndDeleteForFinish(
                              sid, "inst-0", BlockMaskOffset{kSharedLocCount}, kSharedLocCount, {"spec0"}, out));
            }
        });
    }
    for (auto &w : writers) {
        w.join();
    }
    stop_readers.store(true, std::memory_order_release);
    for (auto &r : readers) {
        r.join();
    }

    EXPECT_FALSE(anchor_missing.load());
    EXPECT_TRUE(manager.HasLocationId("shared_loc_0"));
    for (int k = 1; k < kSharedLocCount; ++k) {
        EXPECT_FALSE(manager.HasLocationId("shared_loc_" + std::to_string(k)));
    }
    WriteLocationManager::WriteLocationInfo out;
    ASSERT_TRUE(manager.GetAndDelete("anchor", out));
    EXPECT_FALSE(manager.HasLocationId("shared_loc_0"));
    EXPECT_EQ(0u, manager.ExpireSize());
}

TEST_F(WriteLocationManagerTest, DropByExpirePointTracksEarliestAcrossShards) {
    WriteLocationManager manager({13, 29});
    std::vector<std::string> expired_sessions;
    auto make_unit = [&](const std::string &sid, int64_t expire_point, const std::string &loc) {
        auto unit = std::make_shared<WriteLocationManager::ExpireUnit>();
        unit->write_session_id = sid;
        unit->expire_point = expire_point;
        unit->write_location_info.keys = {expire_point};
        unit->write_location_info.location_ids = {loc};
        unit->callback = [&expired_sessions, sid](WriteLocationInfoPtr) { expired_sessions.push_back(sid); };
        return unit;
    };

    manager.session_id_map_.Put(make_unit("s_late", 3000, "loc_late"));
    manager.session_id_map_.Put(make_unit("s_early", 1000, "loc_early"));
    manager.session_id_map_.Put(make_unit("s_mid", 2000, "loc_mid"));
    ASSERT_EQ(3u, manager.ExpireSize());

    // Nothing expired yet.
    EXPECT_EQ(0, manager.session_id_map_.DropByExpirePoint(500));
    EXPECT_EQ(3u, manager.ExpireSize());
    EXPECT_TRUE(expired_sessions.empty());

    // Expire s_early; next earliest across all shards must be s_mid (2000).
    EXPECT_EQ(2000, manager.session_id_map_.DropByExpirePoint(1000));
    EXPECT_EQ(2u, manager.ExpireSize());
    ASSERT_EQ(1u, expired_sessions.size());
    EXPECT_EQ("s_early", expired_sessions[0]);
    EXPECT_FALSE(manager.HasLocationId("loc_early"));
    EXPECT_TRUE(manager.HasLocationId("loc_mid"));
    EXPECT_TRUE(manager.HasLocationId("loc_late"));

    // Expire remaining sessions; next point returns 0.
    EXPECT_EQ(0, manager.session_id_map_.DropByExpirePoint(5000));
    EXPECT_EQ(0u, manager.ExpireSize());
    EXPECT_EQ(3u, expired_sessions.size());
    EXPECT_FALSE(manager.HasLocationId("loc_mid"));
    EXPECT_FALSE(manager.HasLocationId("loc_late"));
}

TEST_F(WriteLocationManagerTest, ConcurrentExpireAndPutWithSharedLocationId) {
    WriteLocationManager manager({16, 32});
    constexpr int kWriterThreads = 4;
    constexpr int kItersPerThread = 200;
    constexpr int kSharedLocCount = 8;

    // Anchor session holds one refcount on shared_loc_0; racing DropByExpirePoint /
    // DropAll and Put reusing the same location_ids must never drop or underflow refs.
    auto make_unit = [](const std::string &sid, int64_t expire_point, std::vector<std::string> locs) {
        auto unit = std::make_shared<WriteLocationManager::ExpireUnit>();
        unit->write_session_id = sid;
        unit->expire_point = expire_point;
        unit->write_location_info.keys.assign(locs.size(), 1);
        unit->write_location_info.location_ids = std::move(locs);
        unit->callback = [](WriteLocationInfoPtr) {};
        return unit;
    };
    manager.session_id_map_.Put(make_unit("anchor", 1000000000LL, {"shared_loc_0"}));
    ASSERT_TRUE(manager.HasLocationId("shared_loc_0"));

    std::atomic_bool stop{false};
    std::atomic_bool anchor_missing{false};
    std::thread reader([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            if (!manager.HasLocationId("shared_loc_0")) {
                anchor_missing.store(true, std::memory_order_release);
            }
        }
    });
    std::thread expirer([&]() {
        int64_t point = 1;
        while (!stop.load(std::memory_order_acquire)) {
            (void)manager.session_id_map_.DropByExpirePoint(point);
            point += 2;
        }
    });

    std::vector<std::thread> writers;
    for (int t = 0; t < kWriterThreads; ++t) {
        writers.emplace_back([&, t]() {
            for (int i = 0; i < kItersPerThread; ++i) {
                std::vector<std::string> locs;
                locs.reserve(kSharedLocCount);
                for (int k = 0; k < kSharedLocCount; ++k) {
                    locs.push_back("shared_loc_" + std::to_string(k));
                }
                const std::string sid = "exp_s_" + std::to_string(t) + "_" + std::to_string(i);
                manager.session_id_map_.Put(make_unit(sid, i + 1, std::move(locs)));
                ASSERT_TRUE(manager.HasLocationId("shared_loc_0"));
            }
        });
    }
    for (auto &w : writers) {
        w.join();
    }
    stop.store(true, std::memory_order_release);
    expirer.join();
    reader.join();

    EXPECT_FALSE(anchor_missing.load());
    EXPECT_TRUE(manager.HasLocationId("shared_loc_0"));

    // Drain everything (including anchor) via DropAll and verify zero leaked refs.
    manager.DoCleanup();
    EXPECT_EQ(0u, manager.ExpireSize());
    for (int k = 0; k < kSharedLocCount; ++k) {
        EXPECT_FALSE(manager.HasLocationId("shared_loc_" + std::to_string(k)));
    }
}

TEST_F(WriteLocationManagerTest, DiscardSessionsClearsStateWithoutInvokingCallbacks) {
    int callback_count = 0;
    manager_.Put("session_1", {1, 2}, {"loc_1", "loc_2"}, 1000, [&](WriteLocationInfoPtr) { ++callback_count; });
    manager_.Put("session_2", {3}, {"loc_3"}, 1000, [&](WriteLocationInfoPtr) { ++callback_count; });
    ASSERT_EQ(2u, manager_.ExpireSize());
    ASSERT_TRUE(manager_.HasLocationId("loc_1"));
    ASSERT_TRUE(manager_.HasLocationId("loc_3"));

    manager_.DoCleanup(WriteLocationManager::CleanupMode::kDiscardSessions);

    EXPECT_EQ(0, callback_count);
    EXPECT_EQ(0u, manager_.ExpireSize());
    EXPECT_FALSE(manager_.HasLocationId("loc_1"));
    EXPECT_FALSE(manager_.HasLocationId("loc_2"));
    EXPECT_FALSE(manager_.HasLocationId("loc_3"));

    // Explicit kAbortSessions still invokes callbacks for runtime force-release use cases.
    manager_.Put("session_3", {4}, {"loc_4"}, 1000, [&](WriteLocationInfoPtr) { ++callback_count; });
    manager_.DoCleanup(WriteLocationManager::CleanupMode::kAbortSessions);
    EXPECT_EQ(1, callback_count);
    EXPECT_EQ(0u, manager_.ExpireSize());
    EXPECT_FALSE(manager_.HasLocationId("loc_4"));
}

TEST_F(WriteLocationManagerTest, PauseAndDrainExpirationStopsAndDrainsCallbacks) {
    WriteLocationManager manager;
    std::atomic<int> callback_count{0};
    manager.PauseExpiration();
    manager.Start();
    manager.Put("paused_session", {1}, {"loc_paused"}, 0, [&](WriteLocationInfoPtr) { ++callback_count; });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    EXPECT_EQ(0, callback_count.load());
    EXPECT_EQ(1u, manager.ExpireSize());

    // Resuming expiration allows the already-expired session to fire.
    manager.ResumeExpiration();
    for (int i = 0; i < 100 && callback_count.load() == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_EQ(1, callback_count.load());
    EXPECT_EQ(0u, manager.ExpireSize());

    // DrainExpiration waits for an in-flight callback and skips remaining callbacks in the same batch.
    std::mutex cb_mutex;
    std::condition_variable cb_cv;
    bool entered = false;
    bool release = false;
    std::atomic<int> batch_callbacks{0};
    auto make_blocking_cb = [&](WriteLocationInfoPtr) {
        const int order = batch_callbacks.fetch_add(1);
        if (order == 0) {
            std::unique_lock<std::mutex> lock(cb_mutex);
            entered = true;
            cb_cv.notify_all();
            cb_cv.wait_for(lock, std::chrono::seconds(5), [&] { return release; });
        }
    };
    manager.PauseExpiration();
    manager.Put("batch_1", {10}, {"loc_b1"}, 0, make_blocking_cb);
    manager.Put("batch_2", {11}, {"loc_b2"}, 0, make_blocking_cb);
    manager.Put("batch_3", {12}, {"loc_b3"}, 0, make_blocking_cb);
    manager.ResumeExpiration();
    {
        std::unique_lock<std::mutex> lock(cb_mutex);
        ASSERT_TRUE(cb_cv.wait_for(lock, std::chrono::seconds(5), [&] { return entered; }));
    }
    auto drain = std::async(std::launch::async, [&] { manager.DrainExpiration(); });
    EXPECT_EQ(std::future_status::timeout, drain.wait_for(std::chrono::milliseconds(50)));
    {
        std::lock_guard<std::mutex> lock(cb_mutex);
        release = true;
    }
    cb_cv.notify_all();
    drain.get();
    EXPECT_EQ(1, batch_callbacks.load());
    EXPECT_EQ(0u, manager.ExpireSize());
    EXPECT_FALSE(manager.HasLocationId("loc_b1"));
    EXPECT_FALSE(manager.HasLocationId("loc_b2"));
    EXPECT_FALSE(manager.HasLocationId("loc_b3"));
    manager.Stop();
}

} // namespace kv_cache_manager
