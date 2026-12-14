#include "src/master/optimizer/metrics/optimizer_metrics_extension.h"

namespace kv_cache_manager {
std::shared_ptr<OptimizerMetricsExtension> CreateOptimizerExtension(const std::string &type, const std::string &prefix) {
    return nullptr;
}
} // namespace kv_cache_manager
