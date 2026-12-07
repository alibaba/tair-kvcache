#include "src/master/data_storage/backend_factory.h"

#include <utility>

#include "tair_mempool_backend.h"
#ifdef ENABLE_VCNS
#include "vcns_hf3fs_backend.h"
#endif

namespace kv_cache_manager {

std::shared_ptr<DataStorageBackend> CreateStorageBackendExtension(const DataStorageType &type,
                                                                  std::shared_ptr<MetricsRegistry> metrics_registry) {
    switch (type) {
    case DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL:
    case DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL_SSD:
        return std::make_shared<TairMempoolBackend>(std::move(metrics_registry));
#ifdef ENABLE_VCNS
    case DataStorageType::DATA_STORAGE_TYPE_VCNS_HF3FS:
        return std::make_shared<VcnsHf3fsBackend>(std::move(metrics_registry));
#endif
    default:
        return nullptr;
    }
}

} // namespace kv_cache_manager
