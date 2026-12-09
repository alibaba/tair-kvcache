#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <memory>
#include <thread>

#include "src/master/common/logger.h"
#include "src/master/common/unittest.h"
#include "src/master/event/base_event.h"
#include "src/master/event/binary_event_writer.h"
#include "src/master/event/log_event_publisher.h"
#include "src/master/event/spec_events/cache_reclaim_event.h"
#include "src/master/event/spec_events/optimizer_event.h"

using namespace ::testing;

namespace kv_cache_manager {

class LogEventPublisherTest : public TESTBASE {
protected:
    void SetUp() override {
        publisher_ = std::make_unique<LogEventPublisher>();

        log_config_ = GetWorkspacePath() + "/logs/log_publisher.log";
    }

    void TearDown() override {
        if (publisher_) {
            publisher_->Stop();
        }
        publisher_.reset();
    }

    std::unique_ptr<LogEventPublisher> publisher_;
    std::string log_config_;
};

// Test constructor
TEST_F(LogEventPublisherTest, TestConstructor) { EXPECT_NE(publisher_, nullptr); }

// Test initialization
TEST_F(LogEventPublisherTest, TestInit) {
    bool result = publisher_->Init(log_config_);
    EXPECT_TRUE(result);
}

TEST_F(LogEventPublisherTest, TestConfiguredQueueSize) {
    EventPublishersConfig configs;
    ASSERT_TRUE(configs.FromJsonString(R"({"log":{"queue_size":123}})"));
    publisher_ = std::make_unique<LogEventPublisher>(configs.log_event_publisher_config());
    ASSERT_TRUE(publisher_->Init(""));
    EXPECT_EQ(123u, publisher_->basic_queue_->max_queue_size);
}

// Test Publish
TEST_F(LogEventPublisherTest, TestPublish) {
    ASSERT_TRUE(publisher_->Init(log_config_));

    auto event = std::make_shared<BaseEvent>("test_source", "test_component", "test_type");
    event->SetEventTriggerTime();

    bool result = publisher_->Publish(event);
    EXPECT_TRUE(result);

    // Give some time for async processing
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

// Test Stop
TEST_F(LogEventPublisherTest, TestStop) {
    ASSERT_TRUE(publisher_->Init(log_config_));

    bool result = publisher_->Stop();
    EXPECT_TRUE(result);
}

// Test multiple events
TEST_F(LogEventPublisherTest, TestMultipleEvents) {
    ASSERT_TRUE(publisher_->Init(log_config_));

    // Publish multiple events
    for (int i = 0; i < 5; ++i) {
        auto event = std::make_shared<BaseEvent>("source", "component", "type");
        event->SetEventTriggerTime();

        bool result = publisher_->Publish(event);
        EXPECT_TRUE(result);
    }
}

// Test inheritance relationship
TEST_F(LogEventPublisherTest, TestInheritance) {
    // Ensure LogEventPublisher inherits from EventPublisher
    EXPECT_TRUE(dynamic_cast<EventPublisher *>(publisher_.get()) != nullptr);
}

TEST_F(LogEventPublisherTest, TestDefaultProtobufZstdEndToEnd) {
    const std::string out_file = GetPrivateTestRuntimeDataPath() + "/log_pub_e2e/event_publisher.pb.zst";
    std::filesystem::remove_all(std::filesystem::path(out_file).parent_path());

    EventPublishersConfig configs;
    ASSERT_TRUE(configs.FromJsonString(R"({"log":{"file_path":")" + out_file + R"("}})"));
    publisher_ = std::make_unique<LogEventPublisher>(configs.log_event_publisher_config());
    ASSERT_TRUE(publisher_->Init(""));
    EXPECT_EQ(out_file, publisher_->resolved_binary_file_path());

    auto get_ev = std::make_shared<CacheGetEvent>("inst_e2e");
    get_ev->SetEventTriggerTimeUs(10001);
    get_ev->set_trace_id("t1");
    get_ev->SetAddtionalArgs("prefix_match", {1, 2, 3}, {}, BlockMaskOffset(1), -1, {"tp0"});

    auto write_ev = std::make_shared<StartWriteCacheEvent>("inst_e2e");
    write_ev->SetEventTriggerTimeUs(10002);
    write_ev->SetAddtionalArgs("ws1", {1, 2, 3, 4}, {}, BlockMaskOffset(1), {"grp"}, 1800);

    auto finish_ev = std::make_shared<FinishWriteCacheEvent>("inst_e2e");
    finish_ev->SetEventTriggerTimeUs(10003);
    finish_ev->SetAddtionalArgs("ws1", BlockMaskOffset(3));

    auto reclaim_ev = std::make_shared<CacheReclaimSubmitEvent>("inst_e2e");
    reclaim_ev->SetEventTriggerTimeUs(10004);
    reclaim_ev->SetAdditionalArgs({4}, {{"pace://x/4"}}, 10);

    ASSERT_TRUE(publisher_->Publish(get_ev));
    ASSERT_TRUE(publisher_->Publish(write_ev));
    ASSERT_TRUE(publisher_->Publish(finish_ev));
    ASSERT_TRUE(publisher_->Publish(reclaim_ev));
    ASSERT_TRUE(publisher_->Stop());

    std::vector<proto::event::EventRecord> records;
    bool truncated = false;
    ASSERT_TRUE(RotatingBinaryEventWriter::ReadAllRecords(out_file, &records, &truncated));
    EXPECT_FALSE(truncated);
    ASSERT_EQ(records.size(), 4u);
    EXPECT_TRUE(records[0].has_cache_get());
    EXPECT_TRUE(records[1].has_start_write_cache());
    EXPECT_TRUE(records[2].has_finish_write_cache());
    EXPECT_TRUE(records[3].has_cache_reclaim_submit());
    EXPECT_TRUE(records[0].event_id().empty());

    std::filesystem::remove_all(std::filesystem::path(out_file).parent_path());
}

TEST_F(LogEventPublisherTest, TestInheritsAlogPublisherSettings) {
    const std::string dir = GetPrivateTestRuntimeDataPath() + "/alog_inherit_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string conf_path = dir + "/logger.conf";
    {
        std::ofstream ofs(conf_path);
        ofs << "alog.rootLogger=INFO, rootAppender\n"
            << "alog.appender.rootAppender=FileAppender\n"
            << "alog.appender.rootAppender.fileName=" << dir << "/kvcm.log\n"
            << "alog.logger.access=INFO, accessAppender\n"
            << "alog.appender.accessAppender=FileAppender\n"
            << "alog.appender.accessAppender.fileName=" << dir << "/access.log\n"
            << "alog.logger.metrics=INFO, metricsAppender\n"
            << "alog.appender.metricsAppender=FileAppender\n"
            << "alog.appender.metricsAppender.fileName=" << dir << "/metrics.log\n"
            << "alog.logger.publisher=INFO, publisherAppender\n"
            << "alog.appender.publisherAppender=FileAppender\n"
            << "alog.appender.publisherAppender.fileName=" << dir << "/event_publisher.log\n"
            << "alog.appender.publisherAppender.max_file_size=64\n"
            << "alog.appender.publisherAppender.log_keep_count=7\n"
            << "alog.appender.publisherAppender.flush_interval=250\n"
            << "alog.appender.publisherAppender.flush_threshold=512\n"
            << "alog.logger.console=INFO, consoleAppender\n"
            << "alog.appender.consoleAppender=ConsoleAppender\n";
    }

    LoggerBroker::DestroyLogger();
    ASSERT_TRUE(LoggerBroker::InitLogger(conf_path, false));

    publisher_ = std::make_unique<LogEventPublisher>();
    ASSERT_TRUE(publisher_->Init(""));
    EXPECT_EQ(dir + "/event_publisher.pb.zst", publisher_->resolved_binary_file_path());
    EXPECT_EQ(250u, publisher_->flush_interval_ms_);
    ASSERT_NE(nullptr, publisher_->binary_writer_);
    EXPECT_EQ(64ULL * 1024ULL * 1024ULL, publisher_->binary_writer_->options_.max_file_size_bytes);
    EXPECT_EQ(7u, publisher_->binary_writer_->options_.max_keep_count);
    EXPECT_EQ(512ULL * 1024ULL, publisher_->binary_writer_->options_.flush_threshold_bytes);
    ASSERT_TRUE(publisher_->Stop());

    LoggerBroker::DestroyLogger();
    ASSERT_TRUE(LoggerBroker::InitLogger("", false));
    std::filesystem::remove_all(dir);
}

} // namespace kv_cache_manager
