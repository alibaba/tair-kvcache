#include "mooncake_backend.h"

#include <cstdint>
#include <memory>
#include <random>
#include <sstream>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {
namespace {

std::string MakeObjectKey(const std::string &block_key) {
    // A delayed delete uses only the stored key. Never give a new allocation the retired object's name.
    static thread_local const auto prefix = [] {
        std::random_device random;
        return StringUtil::FormatString("%08x%08x%08x", random(), random(), random());
    }();
    static thread_local std::uint64_t sequence = 0;
    return block_key + "." + prefix + std::to_string(++sequence);
}

} // namespace

MooncakeDataStorageItem MooncakeDataStorageItem::FromUri(const DataStorageUri &storage_uri) {
    MooncakeDataStorageItem item;
    item.key = storage_uri.GetParam("key");
    return item;
}

MooncakeBackend::MooncakeBackend(std::shared_ptr<MetricsRegistry> metrics_registry)
    : DataStorageBackend(std::move(metrics_registry)) {}

MooncakeBackend::~MooncakeBackend() {
    auto ec = Close();
    if (EC_OK != ec) {
        KVCM_LOG_WARN("close mooncake backend failed");
    }
}

DataStorageType MooncakeBackend::GetType() { return DataStorageType::DATA_STORAGE_TYPE_MOONCAKE; }

bool MooncakeBackend::Available() { return IsOpen() && IsAvailable(); }

std::shared_ptr<void> MooncakeBackend::GetClient() const {
    // Metrics can outlive the manager's registration of this backend.
    std::lock_guard<std::mutex> lock(client_mutex_);
    return client_;
}

double MooncakeBackend::GetStorageUsageRatio(const std::string &trace_id) const {
    const auto client = GetClient();
    if (!client) {
        return 0.0;
    }
    MooncakeStoreStatus_t status;
    auto ec = mooncake_client_get_store_status(client.get(), &status);
    if (ec != MOONCAKE_ERROR_OK) {
        KVCM_LOG_WARN("get store status failed, error: [%d]", ec);
        return 0.0;
    }
    return status.used_ratio;
}

ErrorCode MooncakeBackend::DoOpen(const StorageConfig &storage_config, const std::string &trace_id) {
    if (auto cfg = std::dynamic_pointer_cast<MooncakeStorageSpec>(storage_config.storage_spec())) {
        spec_ = *cfg;
    } else {
        KVCM_LOG_WARN("unexpected config type, storage config [%s]", storage_config.ToString().c_str());
        return EC_ERROR;
    }

    std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<std::uint64_t> dis;
    const std::uint64_t rand_val = dis(rng);

    std::stringstream regenerate_local_hostname;
    regenerate_local_hostname << spec_.local_hostname() << "_"
                              << "kvcm"
                              << "_" << rand_val;

    // 完成初始化 transfer engine, 并连接 master server
    auto client = mooncake_client_create(regenerate_local_hostname.str().c_str(),
                                         spec_.metadata_connstring().c_str(),
                                         spec_.protocol().c_str(),
                                         spec_.rdma_device().c_str(),
                                         spec_.master_server_entry().c_str());
    if (!client) {
        KVCM_LOG_WARN("create mooncake client failed, regenerate_local_hostname: [%s], config: [%s]",
                      regenerate_local_hostname.str().c_str(),
                      spec_.ToString().c_str());
        return EC_ERROR;
    }

    {
        std::lock_guard<std::mutex> lock(client_mutex_);
        client_.reset(client, mooncake_client_destroy);
        SetOpen(true);
    }
    available_thread_ = std::thread(&MooncakeBackend::DetectAvailableLoop, this);
    KVCM_LOG_INFO("open mooncake backend success, config: [%s]", spec_.ToString().c_str());
    return EC_OK;
}

ErrorCode MooncakeBackend::Close() {
    std::shared_ptr<void> client;
    {
        std::lock_guard<std::mutex> lock(client_mutex_);
        SetOpen(false);
        client.swap(client_);
    }
    stop_cv_.notify_one();
    if (available_thread_.joinable()) {
        available_thread_.join();
    }
    SetAvailable(false);
    KVCM_LOG_INFO("close mooncake backend");
    return EC_OK;
}

std::vector<std::pair<ErrorCode, DataStorageUri>> MooncakeBackend::Create(const std::vector<std::string> &keys,
                                                                          size_t size_per_key,
                                                                          const std::string &trace_id,
                                                                          std::function<void()> cb) {
    std::vector<std::pair<ErrorCode, DataStorageUri>> result;
    result.reserve(keys.size());
    for (const auto &key : keys) {
        DataStorageUri storage_uri;
        storage_uri.SetProtocol(ToString(GetType()));
        storage_uri.SetPath("/");
        storage_uri.SetParam("key", MakeObjectKey(key));
        storage_uri.SetParam("size", std::to_string(size_per_key));
        result.emplace_back(EC_OK, std::move(storage_uri));
    }
    if (cb) {
        cb();
    }
    return result;
}
std::vector<ErrorCode> MooncakeBackend::Delete(const std::vector<DataStorageUri> &storage_uris,
                                               const std::string &trace_id,
                                               std::function<void()> cb) {
    const auto client = GetClient();
    std::vector<ErrorCode> result;
    for (int i = 0; i < storage_uris.size(); i++) {
        MooncakeDataStorageItem item = MooncakeDataStorageItem::FromUri(storage_uris[i]);
        auto err = client ? mooncake_client_remove(client.get(), item.key.c_str()) : MOONCAKE_ERROR_ILLEGAL_CLIENT;
        if (err != MOONCAKE_ERROR_OK) {
            KVCM_LOG_WARN("mooncake remove item failed, key: [%s], error: [%d]", item.key.c_str(), err);
            result.push_back(EC_ERROR);
        } else {
            result.push_back(EC_OK);
        }
    }
    if (cb) {
        cb();
    }
    return result;
}
std::vector<bool> MooncakeBackend::Exist(const std::vector<DataStorageUri> &storage_uris) {
    const auto client = GetClient();
    if (!client) {
        return std::vector<bool>(storage_uris.size(), false);
    }
    std::vector<bool> result;
    for (int i = 0; i < storage_uris.size(); i++) {
        MooncakeDataStorageItem item = MooncakeDataStorageItem::FromUri(storage_uris[i]);
        ErrorCode_t err = mooncake_client_query(client.get(), item.key.c_str());
        if (err == MOONCAKE_ERROR_OK) {
            result.push_back(true);
        } else if (err == MOONCAKE_ERROR_OBJECT_NOT_FOUND) {
            KVCM_LOG_WARN("mooncake lookup item not found, key: [%s]", item.key.c_str());
            result.push_back(false);
        } else {
            KVCM_LOG_WARN("mooncake lookup item failed, key: [%s], error: [%d]", item.key.c_str(), err);
            result.push_back(false);
        }
    }
    return result;
}

bool MooncakeBackend::WaitForStop(std::chrono::seconds delay) {
    std::unique_lock<std::mutex> lock(client_mutex_);
    return stop_cv_.wait_for(lock, delay, [this] { return !IsOpen(); });
}

void MooncakeBackend::DetectAvailableLoop() {
    const auto client = GetClient();
    MooncakeStoreStatus_t status;
    while (IsOpen()) {
        constexpr int detect_retry_count = 10;
        bool healthy = false;
        for (int i = 0; i < detect_retry_count; i++) {
            if (!IsOpen()) {
                return;
            }
            auto ec = mooncake_client_get_store_status(client.get(), &status);
            if (ec != MOONCAKE_ERROR_OK) {
                KVCM_LOG_WARN("get store status failed, error: [%d]", ec);
            } else if (status.healthy) {
                healthy = true;
                break;
            }
            if (WaitForStop(std::chrono::seconds(1))) {
                return;
            }
        }
        SetAvailable(healthy);
        if (WaitForStop(std::chrono::seconds(10))) {
            return;
        }
    }
}

std::vector<ErrorCode> MooncakeBackend::Lock(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    // not supported yet
    return result;
}
std::vector<ErrorCode> MooncakeBackend::UnLock(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    // not supported yet
    return result;
}

} // namespace kv_cache_manager
