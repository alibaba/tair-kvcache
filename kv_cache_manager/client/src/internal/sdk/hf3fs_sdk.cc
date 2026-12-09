#include "kv_cache_manager/client/src/internal/sdk/hf3fs_sdk.h"

#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include "kv_cache_manager/client/src/internal/sdk/deadline_util.h"
#include "kv_cache_manager/client/src/internal/sdk/hf3fs_gpu_util_alias.h"
#include "kv_cache_manager/client/src/internal/sdk/hf3fs_mempool.h"
#include "kv_cache_manager/common/logger.h"

namespace kv_cache_manager {

Hf3fsSdk::~Hf3fsSdk() {
    KVCM_LOG_INFO("Hf3fsSdk destructor");
    ReleaseIovHandle(read_iov_handle_);
    ReleaseIovHandle(write_iov_handle_);
}

ClientErrorCode Hf3fsSdk::Init(const std::shared_ptr<SdkBackendConfig> &sdk_backend_config,
                               const std::shared_ptr<StorageConfig> &storage_config) {
    // delete remaining iov shm to avoid shm space not enough
    DeleteRemainingIovShm();

    auto hf3fs_config = std::dynamic_pointer_cast<Hf3fsSdkConfig>(sdk_backend_config);
    if (!hf3fs_config) {
        KVCM_LOG_WARN("init 3fs sdk failed, unexpected config type: %d",
                      static_cast<uint8_t>(sdk_backend_config->type()));
        return ER_INVALID_SDKBACKEND_CONFIG;
    }
    KVCM_LOG_INFO("init 3fs sdk, config: %s", hf3fs_config->ToString().c_str());

    if (!CheckConfig(*hf3fs_config)) {
        KVCM_LOG_WARN("3fs init failed, check init params failed");
        return ER_INVALID_SDKBACKEND_CONFIG;
    }
    config_ = hf3fs_config;
    timeout_config_ = sdk_backend_config->timeout_config();

    auto gpu_util = std::make_shared<Hf3fsGpuUtil>();
    if (!gpu_util->Init()) {
        KVCM_LOG_WARN("dist storage 3fs init failed, gpu util init failed");
        return ER_SDKINIT_ERROR;
    }

    usrbio_api_ = std::make_shared<Hf3fsUsrbioApi>();

    // read iov
    if (!InitIovHandle(read_iov_handle_, config_->read_iov_block_size(), config_->read_iov_size(), gpu_util)) {
        KVCM_LOG_WARN("init read iov handle failed");
        return ER_SDKINIT_ERROR;
    }

    // write iov
    if (!InitIovHandle(write_iov_handle_, config_->write_iov_block_size(), config_->write_iov_size(), gpu_util)) {
        KVCM_LOG_WARN("init write iov handle failed");
        ReleaseIovHandle(read_iov_handle_);
        return ER_SDKINIT_ERROR;
    }

    // TODO(LXQ): metrics

    return ER_OK;
}

ClientErrorCode Hf3fsSdk::Get(const std::vector<DataStorageUri> &remote_uris, const BlockBuffers &local_buffers) {
    return GetWithDeadline(remote_uris, local_buffers, 0);
}

ClientErrorCode Hf3fsSdk::GetWithDeadline(const std::vector<DataStorageUri> &remote_uris,
                                          const BlockBuffers &local_buffers,
                                          int64_t deadline_ms) {
    if (remote_uris.size() != local_buffers.size()) {
        KVCM_LOG_WARN(
            "get failed, size mismatch, uris size: %lu, buffers size: %lu", remote_uris.size(), local_buffers.size());
        return ER_INVALID_PARAMS;
    }
    deadline_ms = ClampDeadline(timeout_config_.get_timeout_ms(), deadline_ms);

    // 逐 block 准入检查：deadline 已过期则不再为后续 block
    // 创建 Hf3fsUsrbioClient / 发起 I/O。无 deadline（0）时 DeadlineExpired() 恒为 false。
    for (size_t i = 0; i < remote_uris.size(); ++i) {
        if (DeadlineExpired(deadline_ms)) {
            KVCM_LOG_WARN("get skipped, deadline expired, path: %s, done blocks: %zu/%zu, remaining blocks skipped "
                          "to protect caller buffer",
                          remote_uris[i].GetPath().c_str(),
                          i,
                          remote_uris.size());
            return ER_SDK_TIMEOUT;
        }
        auto ec = Get(remote_uris[i], local_buffers[i], deadline_ms);
        if (ec != ER_OK) {
            // WaitIos 到点（泄漏路径）导致的失败须归因为超时，不得吞成普通读错误
            // —— 与 localfile/mooncake 一致，供 wrapper 层归因。
            if (DeadlineExpired(deadline_ms)) {
                return ER_SDK_TIMEOUT;
            }
            return ER_SDKREAD_ERROR;
        }
    }

    return ER_OK;
}

ClientErrorCode Hf3fsSdk::Get(const DataStorageUri &uri, const BlockBuffer &block_buffer, int64_t deadline_ms) const {
    if (block_buffer.iovs.empty()) {
        return ER_OK;
    }

    const auto path = uri.GetPath();
    if (path.empty()) {
        KVCM_LOG_WARN("get failed, path is empty or not exists: %s", path.c_str());
        return ER_INVALID_PARAMS;
    }

    const auto offset_opt = GetFileOffset(uri);
    if (!offset_opt.has_value()) {
        return ER_INVALID_PARAMS;
    }

    auto iovs = block_buffer.iovs;
    iovs.insert(iovs.begin(), Iov{MemoryType::CPU, nullptr, offset_opt.value(), true});

    auto usrbio_client = std::make_shared<Hf3fsUsrbioClient>(
        BuildHf3fsFileConfig(path), read_iov_handle_, write_iov_handle_, usrbio_api_);
    if (!usrbio_client->Read(iovs, deadline_ms)) {
        KVCM_LOG_WARN("get failed, read failed, path: %s", path.c_str());
        return ER_SDKREAD_ERROR;
    }

    return ER_OK;
}

ClientErrorCode Hf3fsSdk::Put(const std::vector<DataStorageUri> &remote_uris,
                              const BlockBuffers &local_buffers,
                              std::shared_ptr<std::vector<DataStorageUri>> actual_remote_uris) {
    return PutWithDeadline(remote_uris, local_buffers, std::move(actual_remote_uris), 0);
}

ClientErrorCode Hf3fsSdk::PutWithDeadline(const std::vector<DataStorageUri> &remote_uris,
                                          const BlockBuffers &local_buffers,
                                          std::shared_ptr<std::vector<DataStorageUri>> actual_remote_uris,
                                          int64_t deadline_ms) {
    if (remote_uris.size() != local_buffers.size()) {
        KVCM_LOG_WARN(
            "put failed, size mismatch, uris size: %lu, buffers size: %lu", remote_uris.size(), local_buffers.size());
        return ER_INVALID_PARAMS;
    }
    deadline_ms = ClampDeadline(timeout_config_.put_timeout_ms(), deadline_ms);

    if (Alloc(remote_uris, *actual_remote_uris) != ER_OK) {
        return ER_SDKALLOC_ERROR;
    }

    // 逐 block 准入检查：deadline 已过期则不再为后续 block
    // 创建 Hf3fsUsrbioClient / 发起 I/O。无 deadline（0）时 DeadlineExpired() 恒为 false。
    for (size_t i = 0; i < remote_uris.size(); ++i) {
        if (DeadlineExpired(deadline_ms)) {
            KVCM_LOG_WARN("put skipped, deadline expired, path: %s, done blocks: %zu/%zu, remaining blocks skipped",
                          remote_uris[i].GetPath().c_str(),
                          i,
                          remote_uris.size());
            return ER_SDK_TIMEOUT;
        }
        auto ec = Put(remote_uris[i], local_buffers[i], deadline_ms);
        if (ec != ER_OK) {
            // WaitIos 到点（泄漏路径）导致的失败须归因为超时，不得吞成普通写错误
            // —— 与 localfile/mooncake 一致，供 wrapper 层归因。
            if (DeadlineExpired(deadline_ms)) {
                return ER_SDK_TIMEOUT;
            }
            return ER_SDKWRITE_ERROR;
        }
    }

    return ER_OK;
}

ClientErrorCode Hf3fsSdk::Put(const DataStorageUri &uri, const BlockBuffer &block_buffer, int64_t deadline_ms) const {
    if (block_buffer.iovs.empty()) {
        return ER_OK;
    }

    const auto path = uri.GetPath();
    if (path.empty()) {
        KVCM_LOG_WARN("put failed, path is empty");
        return ER_INVALID_PARAMS;
    }

    const auto offset_opt = GetFileOffset(uri);
    if (!offset_opt.has_value()) {
        return ER_INVALID_PARAMS;
    }

    auto iovs = block_buffer.iovs;
    iovs.insert(iovs.begin(), Iov{MemoryType::CPU, nullptr, offset_opt.value(), true});

    auto usrbio_client = std::make_shared<Hf3fsUsrbioClient>(
        BuildHf3fsFileConfig(path), read_iov_handle_, write_iov_handle_, usrbio_api_);
    if (!usrbio_client->Write(iovs, deadline_ms)) {
        KVCM_LOG_WARN("put failed, write failed, path: %s", path.c_str());
        return ER_SDKWRITE_ERROR;
    }

    return ER_OK;
}

ClientErrorCode Hf3fsSdk::Alloc(const std::vector<DataStorageUri> &remote_uris,
                                std::vector<DataStorageUri> &alloc_uris) {
    alloc_uris = remote_uris;

    for (const auto &uri : remote_uris) {
        const auto path = uri.GetPath();
        if (path.empty()) {
            KVCM_LOG_WARN("alloc failed, path is empty");
            return ER_SDKALLOC_ERROR;
        }
        if (!CreateDir(std::filesystem::path(path).parent_path())) {
            return ER_SDKALLOC_ERROR;
        }
    }
    return ER_OK;
}

bool Hf3fsSdk::CheckConfig(const Hf3fsSdkConfig &hf3fs_config) const {
    // TODO(LXQ): maybe need to move to Hf3fsSdkConfig::Validate()
    const auto &mountpoint = hf3fs_config.mountpoint();
    if (mountpoint.empty()) {
        KVCM_LOG_WARN("init failed, 3fs mountpoint is empty");
        return false;
    }
    if (!std::filesystem::exists(mountpoint)) {
        KVCM_LOG_WARN("init failed, 3fs mountpoint not exists: %s", mountpoint.c_str());
        return false;
    }

    const auto &root_dir = hf3fs_config.root_dir();
    if (root_dir.empty()) {
        KVCM_LOG_WARN("init failed, 3fs root dir is empty");
        return false;
    }
    const auto root_dir_path = std::filesystem::path(mountpoint) / root_dir;
    if (!std::filesystem::exists(root_dir_path)) {
        KVCM_LOG_WARN("init failed, 3fs root dir not exists: %s", root_dir_path.string().c_str());
        return false;
    }
    return true;
}

void Hf3fsSdk::DeleteRemainingIovShm() const {
    // 删除旧的 shm iov , 避免 shm 空间不够用
    namespace fs = std::filesystem;

    const std::string shm_path = "/dev/shm/";
    const std::string prefix = "hf3fs-iov-";

    try {
        fs::path dir(shm_path);
        if (!fs::exists(dir)) {
            return;
        }
        if (!fs::is_directory(dir)) {
            return;
        }

        const auto threshold = std::chrono::seconds(300); // 5min
        const auto now = fs::file_time_type::clock::now();

        for (const auto &entry : fs::directory_iterator(dir)) {
            if (!fs::is_regular_file(entry.status())) {
                continue;
            }

            std::string filename = entry.path().filename().string();
            if (filename.find(prefix) != 0) {
                continue;
            }

            const auto age = now - fs::last_write_time(entry.path());
            if (age > threshold) {
                try {
                    KVCM_LOG_INFO("remove old shm iov file: %s", filename.c_str());
                    fs::remove(entry.path());
                } catch (const fs::filesystem_error &e) {
                    KVCM_LOG_WARN(
                        "found exception when remove old iov file: %s, exception: %s", filename.c_str(), e.what());
                }
            }
        }
    } catch (const fs::filesystem_error &e) {
        KVCM_LOG_WARN("found exception when remove old iov file, exception: %s", e.what());
    }
}

bool Hf3fsSdk::InitIovHandle(Hf3fsIovHandle &handle,
                             size_t iov_block_size,
                             size_t iov_size,
                             const std::shared_ptr<Hf3fsGpuUtil> &gpu_util) const {
    if (iov_block_size != 0 && iov_size % iov_block_size != 0) {
        iov_size = (iov_size / iov_block_size + 1) * iov_block_size;
    }

    auto iov = CreateIov(config_->mountpoint(), iov_size, iov_block_size);
    if (iov == nullptr) {
        KVCM_LOG_WARN("create iov failed, iov size: %zu, iov block size: %zu", iov_size, iov_block_size);
        return false;
    }

    auto mempool = std::make_shared<Hf3fsMempool>(iov->base, iov_size, iov_block_size);
    if (!mempool->Init()) {
        KVCM_LOG_WARN("mempool init failed, iov base: %p, iov size: %zu, iov block size: %zu",
                      iov->base,
                      iov_size,
                      iov_block_size);
        DestroyIov(iov);
        return false;
    }

    if (gpu_util != nullptr && !gpu_util->RegisterHost(iov->base, iov_size)) {
        KVCM_LOG_WARN("gpu register iov failed, iov base: %p, expect iov size: %zu, actual iov size: %zu",
                      iov->base,
                      iov_size,
                      iov->size);
        DestroyIov(iov);
        return false;
    }
    handle.iov = iov;
    handle.iov_size = iov_size;
    handle.iov_block_size = iov_block_size;
    handle.iov_mempool = mempool;
    handle.gpu_util = gpu_util;
    return true;
}

void Hf3fsSdk::ReleaseIovHandle(Hf3fsIovHandle &iov_handle) {
    if (iov_handle.iov != nullptr) {
        if (iov_handle.gpu_util) {
            iov_handle.gpu_util->UnregisterHost(iov_handle.iov->base);
        }
        DestroyIov(iov_handle.iov);
        iov_handle.iov = nullptr;
    }
    iov_handle.iov_mempool.reset();
    iov_handle.gpu_util.reset();
}

struct hf3fs_iov *Hf3fsSdk::CreateIov(const std::string &mountpoint, size_t iov_size, size_t iov_block_size) const {
    if (mountpoint.empty()) {
        KVCM_LOG_WARN("create iov failed, mountpoint is empty");
        return nullptr;
    }
    if (iov_size <= 0) {
        KVCM_LOG_WARN("create iov failed, iov size is invalid: %zu", iov_size);
        return nullptr;
    }

    auto iov = new struct hf3fs_iov();
    auto ret = usrbio_api_->Hf3fsIovCreate(iov, mountpoint.c_str(), iov_size, iov_block_size, -1);
    if (ret != 0) {
        KVCM_LOG_WARN("3fs iov create failed, errno: %s, mountpoint: %s, iov size: %lu, iov block size: %lu",
                      strerror(-ret),
                      mountpoint.c_str(),
                      iov_size,
                      iov_block_size);
        delete iov;
        iov = nullptr;
        return nullptr;
    }
    // Drop the shared memory name so the buffer can be reclaimed after an abnormal exit.
    usrbio_api_->Hf3fsIovUnlink(iov);
    return iov;
}

void Hf3fsSdk::DestroyIov(struct hf3fs_iov *iov) const {
    if (iov == nullptr) {
        return;
    }
    usrbio_api_->Hf3fsIovDestroy(iov);
    delete iov;
}

Hf3fsFileConfig Hf3fsSdk::BuildHf3fsFileConfig(const std::string &filepath) const {
    Hf3fsFileConfig config;
    config.filepath = filepath;
    config.mountpoint = config_->mountpoint();
    return config;
}

bool Hf3fsSdk::CreateDir(const std::filesystem::path &dir) const {
    if (std::filesystem::exists(dir)) {
        return true;
    }

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        KVCM_LOG_WARN("create directory failed, dir: %s, error: %s", dir.string().c_str(), ec.message().c_str());
        return false;
    }
    return true;
}

std::optional<size_t> Hf3fsSdk::GetFileOffset(const DataStorageUri &uri) const {
    uint64_t blkid = 0;
    size_t size = 0;
    uri.GetParamAs<uint64_t>("blkid", blkid);
    uri.GetParamAs<size_t>("size", size);
    if (size == 0) {
        KVCM_LOG_WARN("get file offset failed, uri size is 0, uri: %s", uri.ToUriString().c_str());
        return std::nullopt;
    }
    return blkid * size;
}

} // namespace kv_cache_manager
