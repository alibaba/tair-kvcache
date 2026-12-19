#include "src/master/data_storage/hf3fs_backend.h"

#include <algorithm>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/master/common/logger.h"
#include "src/master/data_storage/file_allocation.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {

Hf3fsDataStorageItem Hf3fsDataStorageItem::FromUri(const DataStorageUri &storage_uri) {
    Hf3fsDataStorageItem item;
    item.file_path = storage_uri.GetPath();
    return item;
}

Hf3fsBackend::Hf3fsBackend(std::shared_ptr<MetricsRegistry> metrics_registry)
    : DataStorageBackend(std::move(metrics_registry)) {}

DataStorageType Hf3fsBackend::GetType() { return DataStorageType::DATA_STORAGE_TYPE_HF3FS; }

bool Hf3fsBackend::Available() { return IsOpen() && IsAvailable(); }

double Hf3fsBackend::GetStorageUsageRatio(const std::string &trace_id) const { return 0.0; }

ErrorCode Hf3fsBackend::DoOpen(const StorageConfig &storage_config, const std::string &trace_id) {
    if (auto cfg = std::dynamic_pointer_cast<ThreeFSStorageSpec>(storage_config.storage_spec())) {
        spec_ = *cfg;
    } else {
        KVCM_LOG_WARN("unexpected config type, storage config: [%s]", storage_config.ToString().c_str());
        return EC_ERROR;
    }
    if (!DoInit()) {
        KVCM_LOG_WARN("open 3fs backend failed, spec [%s] is not valid", spec_.ToString().c_str());
        return EC_ERROR;
    }
    KVCM_LOG_INFO("open 3fs backend success, spec: [%s]", spec_.ToString().c_str());
    SetOpen(true);
    SetAvailable(true);
    return EC_OK;
};

ErrorCode Hf3fsBackend::Close() {
    KVCM_LOG_INFO("close 3fs backend");
    SetOpen(false);
    SetAvailable(false);
    return EC_OK;
};

std::vector<std::pair<ErrorCode, DataStorageUri>> Hf3fsBackend::Create(const std::vector<std::string> &keys,
                                                                       size_t size_per_key,
                                                                       const std::string &trace_id,
                                                                       std::function<void()> cb) {
    auto result = AllocateStorageFiles(GetType(), base_path_.string(), spec_.key_count_per_file(), keys, size_per_key);
    if (spec_.touch_file_when_create()) {
        const size_t batch_size = std::max(1, spec_.key_count_per_file());
        for (size_t i = 0; i < result.size(); i += batch_size) {
            if (result[i].first == EC_OK) {
                TouchFile(result[i].second.GetPath());
            }
        }
    }
    if (cb) {
        cb();
    }
    return result;
};

std::vector<ErrorCode> Hf3fsBackend::Delete(const std::vector<DataStorageUri> &storage_uris,
                                            const std::string &trace_id,
                                            std::function<void()> cb) {
    auto result = RetireStorageFiles(GetType(), base_path_.string(), storage_uris);
    if (cb) {
        cb();
    }
    return result;
};

std::vector<bool> Hf3fsBackend::Exist(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<bool> result;
    for (int i = 0; i < storage_uris.size(); ++i) {
        Hf3fsDataStorageItem item = Hf3fsDataStorageItem::FromUri(storage_uris[i]);
        bool ret = std::filesystem::exists(item.file_path);
        result.push_back(ret);
    }
    return result;
}

std::vector<ErrorCode> Hf3fsBackend::Lock(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    // not supported yet
    return result;
}

std::vector<ErrorCode> Hf3fsBackend::UnLock(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    // not supported yet
    return result;
}

bool Hf3fsBackend::DoInit() {
    bool need_check_available = config_.check_storage_available_when_open();
    // mountpoint
    if (spec_.mountpoint().empty()) {
        KVCM_LOG_WARN("init 3fs backend failed, mountpoint is empty");
        return false;
    }
    if (need_check_available && !std::filesystem::exists(spec_.mountpoint())) {
        KVCM_LOG_WARN("init 3fs backend failed, mountpoint is not exists");
        return false;
    }
    // root dir
    if (spec_.root_dir().empty()) {
        KVCM_LOG_WARN("init 3fs backend failed, root_dir is empty");
        return false;
    }
    base_path_ = std::filesystem::path(spec_.mountpoint()) / spec_.root_dir();
    if (need_check_available && !std::filesystem::exists(base_path_)) {
        KVCM_LOG_WARN("init 3fs backend failed, root_dir is not exist : [%s]", base_path_.string().c_str());
        return false;
    }
    return true;
}

bool Hf3fsBackend::TouchFile(const std::string &file_path) {
    std::filesystem::path path(file_path);
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
        KVCM_LOG_WARN("Failed to create parent directories for [%s]: [%s]", file_path.c_str(), ec.message().c_str());
        return false;
    }
    std::ofstream ofs(file_path, std::ios::app);
    if (!ofs) {
        KVCM_LOG_WARN("Failed to open or create file [%s]", file_path.c_str());
        return false;
    }
    ofs.close();
    return true;
}

} // namespace kv_cache_manager
