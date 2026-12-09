#include <gtest/gtest.h>
#include <string>

#include "kv_cache_manager/common/unittest.h"
#include "kv_cache_manager/event/event_publishers_config.h"

using namespace ::testing;

namespace kv_cache_manager {

class EventPublishersConfigTest : public TESTBASE {};

TEST_F(EventPublishersConfigTest, TestLogPublisherDefaultsAndOverrides) {
    EventPublishersConfig config;
    ASSERT_TRUE(config.FromJsonString(R"({})"));
    ASSERT_TRUE(config.enable_log_event_publisher());
    const auto &defaults = config.log_event_publisher_config();
    EXPECT_EQ(10000u, defaults.queue_size());
    EXPECT_EQ("protobuf_zstd", defaults.format());
    EXPECT_TRUE(defaults.file_path().empty());
    EXPECT_EQ(1, defaults.zstd_level());
    EXPECT_FALSE(defaults.include_event_id());

    ASSERT_TRUE(config.FromJsonString(
        R"({"log":{"enable":false,"queue_size":123,"file_path":"/tmp/e.pb.zst","zstd_level":3,"include_event_id":true}})"));
    EXPECT_FALSE(config.enable_log_event_publisher());
    const auto &ov = config.log_event_publisher_config();
    EXPECT_EQ(123u, ov.queue_size());
    EXPECT_EQ("protobuf_zstd", ov.format());
    EXPECT_EQ("/tmp/e.pb.zst", ov.file_path());
    EXPECT_EQ(3, ov.zstd_level());
    EXPECT_TRUE(ov.include_event_id());

    EventPublishersConfig restored;
    ASSERT_TRUE(restored.FromJsonString(config.ToJsonString()));
    EXPECT_EQ("protobuf_zstd", restored.log_event_publisher_config().format());
    EXPECT_EQ(3, restored.log_event_publisher_config().zstd_level());
    EXPECT_TRUE(restored.log_event_publisher_config().include_event_id());
}

TEST_F(EventPublishersConfigTest, TestOptimizerPublisherDefaults) {
    EventPublishersConfig config;
    EXPECT_TRUE(config.enable_optimizer_event_publisher());
    ASSERT_TRUE(config.FromJsonString(R"({})"));
    EXPECT_TRUE(config.enable_optimizer_event_publisher());

    ASSERT_TRUE(config.FromJsonString(R"({"optimizer":{}})"));

    const auto &optimizer = config.optimizer_event_publisher_config();
    EXPECT_TRUE(optimizer.enable());
    EXPECT_EQ(100000u, optimizer.queue_size());
    EXPECT_EQ(4u, optimizer.max_subscribers());
    EXPECT_EQ(10000u, optimizer.subscriber_queue_size());
}

TEST_F(EventPublishersConfigTest, TestOptimizerPublisherDisableAndRoundTrip) {
    EventPublishersConfig config;
    ASSERT_TRUE(config.FromJsonString(R"({"optimizer":{"enable":false}})"));
    EXPECT_FALSE(config.enable_optimizer_event_publisher());
    EventPublishersConfig restored;
    ASSERT_TRUE(restored.FromJsonString(config.ToJsonString()));
    EXPECT_FALSE(restored.enable_optimizer_event_publisher());
    ASSERT_TRUE(config.FromJsonString(R"({"optimizer":{}})"));
    EXPECT_TRUE(config.enable_optimizer_event_publisher());
}

TEST_F(EventPublishersConfigTest, TestOptimizerPublisherConfigOverridesDefaults) {
    EventPublishersConfig config;
    ASSERT_TRUE(
        config.FromJsonString(R"({"optimizer":{"queue_size":123,"max_subscribers":2,"subscriber_queue_size":4096}})"));
    const auto &optimizer = config.optimizer_event_publisher_config();
    EXPECT_EQ(123u, optimizer.queue_size());
    EXPECT_EQ(2u, optimizer.max_subscribers());
    EXPECT_EQ(4096u, optimizer.subscriber_queue_size());
}

TEST_F(EventPublishersConfigTest, TestRejectsInvalidConfig) {
    for (const auto &value : {
             std::string("not-json"),
             std::string(R"({"log":[]})"),
             std::string(R"({"log":{"enable":"true"}})"),
             std::string(R"({"log":{"queue_size":0}})"),
             std::string(R"({"log":{"format":"xml"}})"),
             std::string(R"({"log":{"zstd_level":0}})"),
             std::string(R"({"log":{"zstd_level":25}})"),
             std::string(R"({"optimizer":[]})"),
             std::string(R"({"optimizer":{"queue_size":0}})"),
             std::string(R"({"optimizer":{"max_subscribers":0}})"),
             std::string(R"({"optimizer":{"subscriber_queue_size":0}})"),
         }) {
        EventPublishersConfig config;
        EXPECT_FALSE(config.FromJsonString(value)) << value;
    }
}

} // namespace kv_cache_manager
