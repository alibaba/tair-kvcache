#pragma once

#include <memory>
#include <string>
#include <vector>

#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {
struct InstanceSummary;
struct IntervalMetricInfo;
struct MrcMetricInfo;
struct ReuseIntervalMetricInfo;
class OptimizerServiceMetricsCollector;

class OptimizerMetricsExtension {
public:
    virtual ~OptimizerMetricsExtension() = default;
    virtual void Shutdown() = 0;
    virtual void ReportPerQuery(OptimizerServiceMetricsCollector *, const MetricsTags &, const MetricsTags &) = 0;
    virtual void ReportInterval(const std::vector<InstanceSummary> &, const std::vector<IntervalMetricInfo> &,
                                const std::vector<MrcMetricInfo> &, const std::vector<ReuseIntervalMetricInfo> &) = 0;
};

std::shared_ptr<OptimizerMetricsExtension> CreateOptimizerExtension(const std::string &type, const std::string &prefix);
} // namespace kv_cache_manager
