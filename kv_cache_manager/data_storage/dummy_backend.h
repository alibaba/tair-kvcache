#pragma once

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "kv_cache_manager/common/error_code.h"
#include "kv_cache_manager/data_storage/data_storage_backend.h"
#include "kv_cache_manager/data_storage/data_storage_uri.h"
#include "kv_cache_manager/data_storage/storage_config.h"

namespace kv_cache_manager {

class MetricsRegistry;

class DummyBackend : public DataStorageBackend {
public:
    DummyBackend() = delete;
    explicit DummyBackend(std::shared_ptr<MetricsRegistry> metrics_registry);
    ~DummyBackend() override = default;

    DataStorageType GetType() override;
    bool ShouldSkipConfirmedMissingBackendDelete() const override { return true; }
    bool SupportsIdempotentDelete(std::string_view) const override { return idempotent_delete_; }
    void SetSupportsIdempotentDelete(bool enabled) { idempotent_delete_ = enabled; }
    bool Available() override;
    [[nodiscard]] double GetStorageUsageRatio(const std::string &trace_id) const override;

    ErrorCode DoOpen(const StorageConfig &storage_config, const std::string &trace_id) override;
    ErrorCode Close() override;

    std::vector<std::pair<ErrorCode, DataStorageUri>> Create(const std::vector<std::string> &keys,
                                                             std::size_t size_per_key,
                                                             const std::string &trace_id,
                                                             std::function<void()> cb) override;
    std::vector<ErrorCode> Delete(const std::vector<DataStorageUri> &storage_uris,
                                  const std::string &trace_id,
                                  std::function<void()> cb) override;
    std::vector<bool> Exist(const std::vector<DataStorageUri> &storage_uris) override;
    std::vector<bool> MightExist(const std::vector<std::string_view> &storage_uris) override;
    std::vector<ErrorCode> Lock(const std::vector<DataStorageUri> &storage_uris) override;
    std::vector<ErrorCode> UnLock(const std::vector<DataStorageUri> &storage_uris) override;
    std::vector<ErrorCode> Copy(const std::vector<DataStorageUri> &src_uris,
                                const std::vector<DataStorageUri> &dst_uris,
                                const std::string &trace_id) override;

private:
    DummyStorageSpec spec_;
    std::filesystem::path base_path_;
    bool memory_only_ = false;
    bool idempotent_delete_ = false;
};

} // namespace kv_cache_manager
