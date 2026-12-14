#pragma once

#include <memory>
#include <mutex>
#include <string>

#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

class MetricsCollector;
class OnlineOptimizerManager;
class OptimizerMetricsExtension;
struct InstanceSummary;

class OptimizerMetricsReporter {
public:
    OptimizerMetricsReporter(std::shared_ptr<OnlineOptimizerManager> manager,
                             std::shared_ptr<MetricsRegistry> metrics_registry,
                             std::shared_ptr<OptimizerMetricsExtension> extension_reporter = nullptr);
    ~OptimizerMetricsReporter();

    OptimizerMetricsReporter(const OptimizerMetricsReporter &) = delete;
    OptimizerMetricsReporter &operator=(const OptimizerMetricsReporter &) = delete;

    void ReportInterval();
    void ReportPerQuery(MetricsCollector *collector);
    void RemoveInstanceMetrics(const std::string &instance_id);

private:
    // Prevent an in-flight interval snapshot from restoring metrics after instance removal.
    std::mutex interval_report_mutex_;

    std::shared_ptr<OnlineOptimizerManager> manager_;
    std::shared_ptr<MetricsRegistry> metrics_registry_;
    std::shared_ptr<OptimizerMetricsExtension> extension_reporter_;
};

} // namespace kv_cache_manager
