#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "kv_cache_manager/common/jsonizable.h"

namespace kv_cache_manager {

class LogEventPublisherConfig : public Jsonizable {
public:
    static constexpr const char *kFormatProtobufZstd = "protobuf_zstd";
    // COMPAT(legacy-json-event-log): Legacy JSON fallback format via alog; remove once JSON log format is retired.
    static constexpr const char *kFormatJson = "json";

    bool FromRapidValue(const rapidjson::Value &rapid_value) override;
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override;

    bool enable() const { return enable_; }
    std::size_t queue_size() const { return queue_size_; }
    const std::string &format() const { return format_; }
    const std::string &file_path() const { return file_path_; }
    int32_t zstd_level() const { return zstd_level_; }
    bool include_event_id() const { return include_event_id_; }

    void set_format(const std::string &format) { format_ = format; }

private:
    bool enable_ = true;
    std::size_t queue_size_ = 10000;
    std::string format_ = kFormatProtobufZstd;
    // Empty means deriving the file path and rotation/flush parameters from alog's publisherAppender config.
    std::string file_path_;
    int32_t zstd_level_ = 1;
    bool include_event_id_ = false;
};

class OptimizerEventPublisherConfig : public Jsonizable {
public:
    bool FromRapidValue(const rapidjson::Value &rapid_value) override;
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override;

    bool enable() const { return enable_; }
    std::size_t queue_size() const { return queue_size_; }
    std::size_t max_subscribers() const { return max_subscribers_; }
    std::size_t subscriber_queue_size() const { return subscriber_queue_size_; }

private:
    bool enable_ = false;
    std::size_t queue_size_ = 100000;
    std::size_t max_subscribers_ = 4;
    std::size_t subscriber_queue_size_ = 10000;
};

class EventPublishersConfig : public Jsonizable {
public:
    bool FromRapidValue(const rapidjson::Value &rapid_value) override;
    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override;

    bool enable_log_event_publisher() const { return log_.enable(); }
    const LogEventPublisherConfig &log_event_publisher_config() const { return log_; }
    bool enable_optimizer_event_publisher() const { return optimizer_.enable(); }
    const OptimizerEventPublisherConfig &optimizer_event_publisher_config() const { return optimizer_; }

private:
    LogEventPublisherConfig log_;
    OptimizerEventPublisherConfig optimizer_;
};

} // namespace kv_cache_manager
