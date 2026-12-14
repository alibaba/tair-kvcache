#pragma once

#include <cstdint>
#include <memory>

namespace kv_cache_manager {

enum class DataStorageType : uint8_t;
class DataStorageBackend;
class MetricsRegistry;

// The build selects one implementation of this factory. Unsupported types
// return nullptr; shared storage-management code does not include backend
// implementation headers or own their process-scoped services.
std::shared_ptr<DataStorageBackend> CreateStorageBackendExtension(const DataStorageType &type,
                                                                  std::shared_ptr<MetricsRegistry> metrics_registry);

} // namespace kv_cache_manager
