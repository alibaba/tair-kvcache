#include "kv_cache_manager/client/src/internal/sdk/sdk_extension.h"

#include "tair_mempool_sdk.h"

namespace kv_cache_manager {

std::shared_ptr<SdkInterface> CreateSdkExtension(const DataStorageType &type) {
    switch (type) {
    case DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL:
    case DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD:
        return std::make_shared<TairMempoolSdk>();
    default:
        return nullptr;
    }
}

} // namespace kv_cache_manager
