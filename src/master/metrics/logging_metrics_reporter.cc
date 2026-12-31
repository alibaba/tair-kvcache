#include "src/master/metrics/logging_metrics_reporter.h"

#include <sstream>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

bool LoggingMetricsReporter::Init(std::shared_ptr<CacheManager> cache_manager,
                                  std::shared_ptr<MetricsRegistry> metrics_registry,
                                  const std::string &config,
                                  const MetricsTags &common_tags) {
    return LocalMetricsReporter::Init(cache_manager, metrics_registry, config, common_tags);
}

void LoggingMetricsReporter::ReportPerQuery(MetricsCollector *collector, std::optional<bool> request_failed) {
    LocalMetricsReporter::ReportPerQuery(collector, request_failed);

    if (metrics_registry_ == nullptr) {
        return;
    }

    std::vector<MetricsRegistry::metrics_tuple_t> all_metrics;
    metrics_registry_->GetAllMetrics(all_metrics);

    std::ostringstream ss;
    ss << "[Report_Query_Metrics_By_Print]|";
    for (const auto &[name, tags, val] : all_metrics) {
        // name
        ss << "[";
        if (!metrics_prefix_.empty()) {
            ss << metrics_prefix_ << ".";
        }
        ss << name << "]:";

        // tags
        ss << "[";
        for (const auto &[tag_name, tag_value] : tags) {
            ss << "{" << tag_name << ":" << tag_value << "}";
        }
        ss << "]:";

        // value
        if (std::holds_alternative<CounterValue>(val->value)) {
            ss << std::get<CounterValue>(val->value).load();
        } else if (std::holds_alternative<GaugeValue>(val->value)) {
            ss << std::get<GaugeValue>(val->value).load();
        } else {
            ss << "<unknown_value_type>";
        }

        ss << "|";
    }

    // TODO 要使用专门的logger防止截断
    KVCM_METRICS_LOG(ss.str());
}

void LoggingMetricsReporter::ReportInterval() {
    LocalMetricsReporter::ReportInterval();

    if (metrics_registry_ == nullptr) {
        return;
    }

    std::vector<MetricsRegistry::metrics_tuple_t> all_metrics;
    metrics_registry_->GetAllMetrics(all_metrics);

    std::ostringstream ss;
    ss << "[Report_Interval_By_Print]|";
    // Keep executor metrics visible even when the complete registry snapshot
    // exceeds the logger's maximum message length on a large instance fleet.
    std::ostringstream executor;
    executor << "[Report_Request_Executor_Metrics_By_Print]|";
    bool has_executor_metrics = false;
    for (const auto &[name, tags, val] : all_metrics) {
        if (name.rfind("service.report_event_body_", 0) == 0 ||
            (name.rfind("service.request_", 0) == 0 && name.rfind("service.request_queue_wait_seconds_", 0) != 0)) {
            has_executor_metrics = true;
            executor << "[";
            if (!metrics_prefix_.empty()) {
                executor << metrics_prefix_ << ".";
            }
            executor << name << "]:";
            if (auto path = tags.find("path"); path != tags.end()) {
                executor << "[{path:" << path->second << "}]:";
            }
            if (std::holds_alternative<CounterValue>(val->value)) {
                executor << std::get<CounterValue>(val->value).load();
            } else if (std::holds_alternative<GaugeValue>(val->value)) {
                executor << std::get<GaugeValue>(val->value).load();
            }
            executor << "|";
        }
        // name
        ss << "[";
        if (!metrics_prefix_.empty()) {
            ss << metrics_prefix_ << ".";
        }
        ss << name << "]:";

        // tags
        ss << "[";
        for (const auto &[tag_name, tag_value] : tags) {
            ss << "{" << tag_name << ":" << tag_value << "}";
        }
        ss << "]:";

        // value
        if (std::holds_alternative<CounterValue>(val->value)) {
            ss << std::get<CounterValue>(val->value).load();
        } else if (std::holds_alternative<GaugeValue>(val->value)) {
            ss << std::get<GaugeValue>(val->value).load();
        } else {
            ss << "<unknown_value_type>";
        }

        ss << "|";
    }

    if (has_executor_metrics) {
        KVCM_METRICS_LOG(executor.str());
    }
    KVCM_METRICS_LOG(ss.str());
}

} // namespace kv_cache_manager
