#pragma once
#include <memory>

namespace kv_cache_manager {
class MetricsReporter;
const char *ExtensionReporterName();
std::shared_ptr<MetricsReporter> CreateExtensionReporter();
} // namespace kv_cache_manager
