#include "src/master/event/log_event_publisher.h"

#include <chrono>
#include <filesystem>
#include <queue>
#include <utility>

#include "src/master/common/jsonizable.h"
#include "src/master/common/logger.h"

namespace kv_cache_manager {

LogEventPublisher::LogEventPublisher() : LogEventPublisher(LogEventPublisherConfig{}) {}

LogEventPublisher::LogEventPublisher(const LogEventPublisherConfig &config) : config_(config) {}

LogEventPublisher::~LogEventPublisher() {
    if (running_) {
        Stop();
    }
}

std::string LogEventPublisher::ResolveBinaryFilePath(const std::string &init_config,
                                                     const std::string &alog_file_name) const {
    if (!config_.file_path().empty()) {
        return config_.file_path();
    }
    if (!init_config.empty()) {
        const std::filesystem::path init_path(init_config);
        if (init_path.extension() == ".zst") {
            return init_config;
        }
        const auto parent = init_path.parent_path();
        return parent.empty() ? "event_publisher.pb.zst" : (parent / "event_publisher.pb.zst").string();
    }
    const std::filesystem::path pub_log_path(alog_file_name);
    const auto parent = pub_log_path.parent_path();
    return parent.empty() ? "event_publisher.pb.zst" : (parent / "event_publisher.pb.zst").string();
}

bool LogEventPublisher::Init(const std::string &config) {
    if (running_) {
        return true;
    }
    InitBasicQueue(config_.queue_size());

    // COMPAT(legacy-json-event-log): Remove format switch and else branch when retiring legacy JSON format.
    use_binary_format_ = (config_.format() == LogEventPublisherConfig::kFormatProtobufZstd);
    if (use_binary_format_) {
        // Align file directory, rotation, keep count, and flush thresholds directly with alog's publisherAppender.
        const auto alog_settings = LoggerBroker::GetPublisherLogSettings();
        resolved_binary_file_path_ = ResolveBinaryFilePath(config, alog_settings.file_name);
        flush_interval_ms_ = alog_settings.flush_interval_ms;

        RotatingBinaryEventWriter::Options writer_opts;
        writer_opts.file_path = resolved_binary_file_path_;
        writer_opts.max_file_size_bytes = alog_settings.max_file_size_mb * 1024ULL * 1024ULL;
        writer_opts.max_keep_count = alog_settings.log_keep_count;
        writer_opts.zstd_level = config_.zstd_level();
        writer_opts.flush_threshold_bytes = alog_settings.flush_threshold_bytes;

        binary_writer_ = std::make_unique<RotatingBinaryEventWriter>();
        if (!binary_writer_->Init(writer_opts)) {
            KVCM_LOG_ERROR("Failed to init RotatingBinaryEventWriter for path %s", resolved_binary_file_path_.c_str());
            binary_writer_.reset();
            return false;
        }
        KVCM_LOG_INFO("LogEventPublisher initialized in protobuf_zstd mode (aligned with alog publisherAppender): "
                      "file=%s max_file_size_mb=%llu max_keep_count=%zu zstd_level=%d flush_interval_ms=%llu "
                      "flush_threshold_bytes=%llu include_event_id=%d",
                      resolved_binary_file_path_.c_str(),
                      static_cast<unsigned long long>(alog_settings.max_file_size_mb),
                      alog_settings.log_keep_count,
                      config_.zstd_level(),
                      static_cast<unsigned long long>(flush_interval_ms_),
                      static_cast<unsigned long long>(alog_settings.flush_threshold_bytes),
                      config_.include_event_id() ? 1 : 0);
    } else {
        // COMPAT(legacy-json-event-log): Legacy JSON mode via alog.
        KVCM_LOG_INFO("LogEventPublisher initialized in legacy json mode: queue_size=%zu", config_.queue_size());
    }

    running_ = true;
    worker_ = std::thread(&LogEventPublisher::WorkerThread, this);
    return true;
}

bool LogEventPublisher::Publish(const std::shared_ptr<BaseEvent> &event) {
    if (!event) {
        return false;
    }

    if (!running_) {
        return false;
    }
    if (!BasicEnqueue(event)) {
        KVCM_LOG_WARN("Event queue full, dropping event (dropped=%zu)", BasicDroppedCount());
        return false;
    }
    KVCM_LOG_DEBUG("Event enqueued successfully");
    return true;
}

bool LogEventPublisher::Stop() {
    if (!running_) {
        if (binary_writer_) {
            binary_writer_->Close();
            binary_writer_.reset();
        }
        return true;
    }
    running_ = false;
    if (basic_queue_) {
        basic_queue_->queue_cv.notify_all();
    }

    if (worker_.joinable()) {
        worker_.join();
    }
    ClearBasicQueue();
    if (binary_writer_) {
        binary_writer_->Close();
        binary_writer_.reset();
    }

    return true;
}

void LogEventPublisher::WorkerThread() {
    proto::event::EventRecord reusable_record;
    const auto flush_interval = std::chrono::milliseconds(flush_interval_ms_);
    auto last_flush_time = std::chrono::steady_clock::now();

    while (true) {
        std::queue<std::shared_ptr<BaseEvent>> batch;
        {
            std::unique_lock<std::mutex> lock(basic_queue_->queue_mutex);
            if (basic_queue_->event_queue.empty() && running_) {
                if (use_binary_format_) {
                    basic_queue_->queue_cv.wait_for(
                        lock, flush_interval, [this] { return !basic_queue_->event_queue.empty() || !running_; });
                } else {
                    // COMPAT(legacy-json-event-log): Legacy JSON mode wait.
                    basic_queue_->queue_cv.wait(lock,
                                                [this] { return !basic_queue_->event_queue.empty() || !running_; });
                }
            }
            if (!basic_queue_->event_queue.empty()) {
                batch.swap(basic_queue_->event_queue);
                basic_queue_->queue_size.store(0, std::memory_order_relaxed);
            } else if (!running_) {
                break;
            }
        }

        while (!batch.empty()) {
            WriteEventToFile(batch.front(), &reusable_record);
            batch.pop();
        }

        if (use_binary_format_ && binary_writer_) {
            const auto now = std::chrono::steady_clock::now();
            if (now - last_flush_time >= flush_interval) {
                binary_writer_->Flush();
                last_flush_time = now;
            }
        }
    }

    if (use_binary_format_ && binary_writer_) {
        binary_writer_->Flush();
    }
}

void LogEventPublisher::WriteEventToFile(const std::shared_ptr<BaseEvent> &event,
                                         proto::event::EventRecord *reusable_record) {
    if (!event) {
        return;
    }

    if (use_binary_format_) {
        if (!binary_writer_ || !reusable_record) {
            return;
        }
        reusable_record->Clear();
        event->FillProto(reusable_record, config_.include_event_id());
        binary_writer_->Write(*reusable_record);
        return;
    }

    // COMPAT(legacy-json-event-log): Legacy JSON write via alog.
    KVCM_PUBLISHER_LOG(FormatEvent(event));
}

// COMPAT(legacy-json-event-log): Remove FormatEvent() when retiring legacy JSON format.
std::string LogEventPublisher::FormatEvent(const std::shared_ptr<BaseEvent> &event) const {
    if (!event) {
        return "{}";
    }
    return event->ToJsonString();
}

} // namespace kv_cache_manager
