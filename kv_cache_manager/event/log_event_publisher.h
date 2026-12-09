#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

#include "kv_cache_manager/event/binary_event_writer.h"
#include "kv_cache_manager/event/event_publisher.h"
#include "kv_cache_manager/event/event_publishers_config.h"

namespace kv_cache_manager {
class BaseEvent;
class CacheGetEvent;
class StartWriteCacheEvent;
class FinishWriteCacheEvent;
} // namespace kv_cache_manager

namespace kv_cache_manager {

class LogEventPublisher : public EventPublisher {
public:
    LogEventPublisher();
    explicit LogEventPublisher(const LogEventPublisherConfig &config);
    ~LogEventPublisher() override;

    bool Init(const std::string &config) override;
    bool Publish(const std::shared_ptr<BaseEvent> &event) override;
    bool Stop() override;

    const std::string &resolved_binary_file_path() const { return resolved_binary_file_path_; }

private:
    struct ReusableEventRecordPool;

    std::string ResolveBinaryFilePath(const std::string &init_config, const std::string &alog_file_name) const;
    void WorkerThread();
    bool WriteEventToFile(const std::shared_ptr<BaseEvent> &event, ReusableEventRecordPool *record_pool);
    // COMPAT(legacy-json-event-log): Remove FormatEvent() when retiring legacy JSON format.
    std::string FormatEvent(const std::shared_ptr<BaseEvent> &event) const;

private:
    LogEventPublisherConfig config_;
    // COMPAT(legacy-json-event-log): Only false when format="json"; remove when retiring legacy JSON format.
    bool use_binary_format_ = true;
    std::string resolved_binary_file_path_;
    uint64_t flush_interval_ms_ = 100;
    std::unique_ptr<RotatingBinaryEventWriter> binary_writer_;
    std::thread worker_;
};

} // namespace kv_cache_manager
