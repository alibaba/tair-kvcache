#pragma once

#include <cstddef>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "src/master/event/event_publisher.h"
#include "src/master/event/event_publishers_config.h"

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

private:
    void WorkerThread();
    void WriteEventToFile(const std::shared_ptr<BaseEvent> &event);
    std::string FormatEvent(const std::shared_ptr<BaseEvent> &event) const;

private:
    LogEventPublisherConfig config_;
    std::thread worker_;
};

} // namespace kv_cache_manager
