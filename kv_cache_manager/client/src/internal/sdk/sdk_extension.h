#pragma once

#include <cstdint>
#include <memory>

namespace kv_cache_manager {

enum class DataStorageType : uint8_t;
class SdkInterface;

// A selected implementation creates SDKs for storage types supplied by extensions.
// Unsupported types return nullptr. Initialization stays in SdkFactory.
std::shared_ptr<SdkInterface> CreateSdkExtension(const DataStorageType &type);

} // namespace kv_cache_manager
