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

TEST_F(WriteLocationManagerTest, PartialFinishKeepsOnlyRetainedLocationsUnderOriginalSession) {
    std::vector<int64_t> expired_keys;
    std::vector<std::string> expired_locations;
    manager_.Put("session", "instance", {1, 2, 3}, {"id1", "id2", "id3"}, {"kv"}, 600,
                 [&](WriteLocationInfoPtr info) {
                     expired_keys = std::move(info->keys);
                     expired_locations = std::move(info->location_ids);
                 });
    const BlockMask success = BlockMaskVector{true, false, false};
    const BlockMaskVector overlapping{true, true, false};
    const BlockMaskVector malformed{false, true};
    const BlockMaskVector retain{false, true, false};
    WriteLocationManager::WriteLocationInfo settled;
    using Result = WriteLocationManager::TakeResult;
    EXPECT_EQ(Result::BLOCK_MASK_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "instance", success, 3, {"kv"}, settled, &overlapping));
    EXPECT_EQ(Result::BLOCK_MASK_MISMATCH,
              manager_.GetAndDeleteForFinish("session", "instance", success, 3, {"kv"}, settled, &malformed));
    EXPECT_TRUE(manager_.HasLocationId("id1"));
    EXPECT_TRUE(manager_.HasLocationId("id2"));
    EXPECT_TRUE(manager_.HasLocationId("id3"));

    ASSERT_EQ(Result::SUCCESS,
              manager_.GetAndDeleteForFinish("session", "instance", success, 3, {"kv"}, settled, &retain));
    EXPECT_EQ((std::vector<int64_t>{1, 2, 3}), settled.keys);
    EXPECT_EQ(1u, manager_.ExpireSize());
    EXPECT_FALSE(manager_.HasLocationId("id1"));
    EXPECT_TRUE(manager_.HasLocationId("id2"));
    EXPECT_FALSE(manager_.HasLocationId("id3"));
    EXPECT_EQ(Result::ALREADY_PARTIALLY_FINISHED,
              manager_.GetAndDeleteForFinish("session", "instance", success, 3, {"kv"}, settled, &retain));
    EXPECT_EQ(Result::ALREADY_PARTIALLY_FINISHED,
              manager_.GetAndDeleteForFinish("session", "instance", BlockMaskOffset{0}, {}, {}, settled));
    EXPECT_TRUE(manager_.HasLocationId("id2"));

    manager_.DoCleanup();
    EXPECT_EQ((std::vector<int64_t>{2}), expired_keys);
    EXPECT_EQ((std::vector<std::string>{"id2"}), expired_locations);
    EXPECT_EQ(0u, manager_.ExpireSize());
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

} // namespace kv_cache_manager
