#include "kv_cache_manager/event/log_event_publisher.h"

#include <array>
#include <chrono>
#include <filesystem>
#include <queue>
#include <typeindex>
#include <utility>

#include "kv_cache_manager/common/jsonizable.h"
#include "kv_cache_manager/common/logger.h"

namespace kv_cache_manager {

namespace {

void ClearRecordKeepPayload(proto::event::EventRecord *record) {
    record->clear_event_id();
    record->clear_source();
    record->clear_component();
    record->clear_trigger_time_us();
    record->clear_custom_component();
    record->clear_custom_type();
    switch (record->payload_case()) {
    case proto::event::EventRecord::kCacheGet:
        record->mutable_cache_get()->Clear();
        break;
    case proto::event::EventRecord::kStartWriteCache:
        record->mutable_start_write_cache()->Clear();
        break;
    case proto::event::EventRecord::kFinishWriteCache:
        record->mutable_finish_write_cache()->Clear();
        break;
    case proto::event::EventRecord::kCacheReclaimSubmit:
        record->mutable_cache_reclaim_submit()->Clear();
        break;
    case proto::event::EventRecord::kMigrationSubmitted:
        record->mutable_migration_submitted()->Clear();
        break;
    case proto::event::EventRecord::kMigrationCompleted:
        record->mutable_migration_completed()->Clear();
        break;
    case proto::event::EventRecord::kMigrationMarkAdd:
        record->mutable_migration_mark_add()->Clear();
        break;
    case proto::event::EventRecord::kMigrationMarkConsumed:
        record->mutable_migration_mark_consumed()->Clear();
        break;
    case proto::event::EventRecord::kMigrationMarkExpired:
        record->mutable_migration_mark_expired()->Clear();
        break;
    case proto::event::EventRecord::kOptimizerQueryHit:
        record->mutable_optimizer_query_hit()->Clear();
        break;
    case proto::event::EventRecord::PAYLOAD_NOT_SET:
    default:
        record->clear_payload();
        break;
    }
}

} // namespace

struct LogEventPublisher::ReusableEventRecordPool {
    static constexpr size_t kMaxCachedRecords = 8;
    static constexpr int kMaxRetainedRecordBytes = 4 * 1024 * 1024;

    struct Slot {
        std::type_index type_key{typeid(void)};
        uint64_t last_used{0};
        proto::event::EventRecord record;
    };

    proto::event::EventRecord *Acquire(const BaseEvent &event) {
        const std::type_index key(typeid(event));
        for (size_t i = 0; i < count_; ++i) {
            if (slots_[i].type_key == key) {
                slots_[i].last_used = ++tick_;
                ClearRecordKeepPayload(&slots_[i].record);
                return &slots_[i].record;
            }
        }
        Slot *target = nullptr;
        if (count_ < kMaxCachedRecords) {
            target = &slots_[count_++];
        } else {
            size_t victim = 0;
            for (size_t i = 1; i < kMaxCachedRecords; ++i) {
                if (slots_[i].last_used < slots_[victim].last_used) {
                    victim = i;
                }
            }
            target = &slots_[victim];
            target->record.Clear();
        }
        target->type_key = key;
        target->last_used = ++tick_;
        return &target->record;
    }

    static void ReleaseIfOversized(proto::event::EventRecord *record) {
        if (record && record->GetCachedSize() > kMaxRetainedRecordBytes) {
            *record = proto::event::EventRecord();
        }
    }

    std::array<Slot, kMaxCachedRecords> slots_;
    size_t count_{0};
    uint64_t tick_{0};
};

LogEventPublisher::LogEventPublisher() : LogEventPublisher(LogEventPublisherConfig{}) {}

LogEventPublisher::LogEventPublisher(const LogEventPublisherConfig &config) : config_(config) {}

LogEventPublisher::~LogEventPublisher() {
    if (running_ && !Stop()) {
        KVCM_LOG_WARN("Failed to stop log event publisher for %s", resolved_binary_file_path_.c_str());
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
        const std::filesystem::path parent = init_path.parent_path();
        return parent.empty() ? "event_publisher.pb.zst" : (parent / "event_publisher.pb.zst").string();
    }
    const std::filesystem::path pub_log_path(alog_file_name);
    const std::filesystem::path parent = pub_log_path.parent_path();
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
        const LoggerBroker::PublisherLogSettings alog_settings = LoggerBroker::GetPublisherLogSettings();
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
    if (running_) {
        {
            std::lock_guard<std::mutex> lock(basic_queue_->queue_mutex);
            running_ = false;
        }
        basic_queue_->queue_cv.notify_all();
        if (worker_.joinable()) {
            worker_.join();
        }
        ClearBasicQueue();
    }
    if (binary_writer_) {
        const bool closed = binary_writer_->Close();
        binary_writer_.reset();
        return closed;
    }
    return true;
}

void LogEventPublisher::WorkerThread() {
    ReusableEventRecordPool record_pool;
    const std::chrono::milliseconds flush_interval(flush_interval_ms_);
    constexpr std::chrono::seconds kWriteFailureWarnInterval(5);
    auto last_flush_time = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point last_failure_warn_time{};
    uint64_t total_write_failures = 0;
    uint64_t interval_write_failures = 0;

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
            const bool ok = WriteEventToFile(batch.front(), &record_pool);
            batch.pop();
            if (!ok) {
                ++total_write_failures;
                ++interval_write_failures;
                const auto now = std::chrono::steady_clock::now();
                if (last_failure_warn_time == std::chrono::steady_clock::time_point{} ||
                    now - last_failure_warn_time >= kWriteFailureWarnInterval) {
                    KVCM_LOG_WARN("Failed to write %llu binary events to %s (total_failed=%llu)",
                                  static_cast<unsigned long long>(interval_write_failures),
                                  resolved_binary_file_path_.c_str(),
                                  static_cast<unsigned long long>(total_write_failures));
                    interval_write_failures = 0;
                    last_failure_warn_time = now;
                }
            } else if (interval_write_failures > 0) {
                KVCM_LOG_WARN("Recovered binary event writing to %s after %llu additional dropped events "
                              "(total_failed=%llu)",
                              resolved_binary_file_path_.c_str(),
                              static_cast<unsigned long long>(interval_write_failures),
                              static_cast<unsigned long long>(total_write_failures));
                interval_write_failures = 0;
                last_failure_warn_time = std::chrono::steady_clock::now();
            }
        }

        if (use_binary_format_ && binary_writer_) {
            const auto now = std::chrono::steady_clock::now();
            if (now - last_flush_time >= flush_interval) {
                if (!binary_writer_->Flush() && (last_failure_warn_time == std::chrono::steady_clock::time_point{} ||
                                                 now - last_failure_warn_time >= kWriteFailureWarnInterval)) {
                    KVCM_LOG_WARN("Failed to flush binary events to %s", resolved_binary_file_path_.c_str());
                    last_failure_warn_time = now;
                }
                last_flush_time = now;
            }
        }
    }

    if (interval_write_failures > 0) {
        KVCM_LOG_WARN("Dropped %llu binary events to %s before stop (total_failed=%llu)",
                      static_cast<unsigned long long>(interval_write_failures),
                      resolved_binary_file_path_.c_str(),
                      static_cast<unsigned long long>(total_write_failures));
    }
}

bool LogEventPublisher::WriteEventToFile(const std::shared_ptr<BaseEvent> &event,
                                         ReusableEventRecordPool *record_pool) {
    if (!event) {
        return true;
    }

    if (use_binary_format_) {
        if (!binary_writer_ || !record_pool) {
            return false;
        }
        proto::event::EventRecord *record = record_pool->Acquire(*event);
        event->FillProto(record, config_.include_event_id());
        const bool ok = binary_writer_->Write(*record);
        ReusableEventRecordPool::ReleaseIfOversized(record);
        return ok;
    }

    // COMPAT(legacy-json-event-log): Legacy JSON write via alog.
    KVCM_PUBLISHER_LOG(FormatEvent(event));
    return true;
}

// COMPAT(legacy-json-event-log): Remove FormatEvent() when retiring legacy JSON format.
std::string LogEventPublisher::FormatEvent(const std::shared_ptr<BaseEvent> &event) const {
    if (!event) {
        return "{}";
    }
    return event->ToJsonString();
}

} // namespace kv_cache_manager
