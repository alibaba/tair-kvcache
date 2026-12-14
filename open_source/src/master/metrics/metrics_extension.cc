#include "src/master/metrics/metrics_extension.h"

namespace kv_cache_manager {
const char *ExtensionReporterName() { return ""; }
std::shared_ptr<MetricsReporter> CreateExtensionReporter() { return nullptr; }
} // namespace kv_cache_manager
