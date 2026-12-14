#include "nfs_backend.h"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <random>
#include <string_view>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/master/common/logger.h"
#include "src/master/common/string_util.h"
#include "src/master/metrics/metrics_registry.h"

namespace kv_cache_manager {
namespace {

constexpr std::string_view kAllocationMarker = ".kvcm-";
constexpr size_t kRandomPrefixLength = 24;

bool IsFilePathValid(std::string_view path, bool absolute) {
    // URI delimiters and embedded NULs can hide the allocation suffix from a reader.
    if (path.empty() || (path.front() == '/') != absolute || path.find_first_of("?#\r\n\t") != std::string_view::npos ||
        path.find('\0') != std::string_view::npos) {
        return false;
    }
    if (path.find("..") != std::string_view::npos) {
        for (const auto &component : std::filesystem::path(path)) {
            if (component == "..") {
                return false;
            }
        }
    }
    return true;
}

std::string NewFileSuffix(size_t count) {
    // A stale replica or writer may still hold the previous path for this key.
    static thread_local const auto prefix = [] {
        std::random_device random;
        return std::string(kAllocationMarker) + StringUtil::FormatString("%08x%08x%08x", random(), random(), random());
    }();
    static thread_local std::uint64_t sequence = 0;
    return prefix + std::to_string(++sequence) + "-" + std::to_string(count);
}

// Legacy paths do not identify an allocation, so a delayed delete must leave them alone.
size_t FileBlockCount(std::string_view path) {
    const auto marker = path.rfind(kAllocationMarker);
    if (marker == std::string::npos) {
        return 0;
    }
    const auto suffix = path.substr(marker + kAllocationMarker.size());
    const auto separator = suffix.find('-');
    if (separator == std::string_view::npos || separator <= kRandomPrefixLength ||
        suffix.find_first_not_of("0123456789abcdef") != separator ||
        suffix.find_first_not_of("0123456789", kRandomPrefixLength) != separator) {
        return 0;
    }
    size_t count = 0;
    const auto end = suffix.data() + suffix.size();
    const auto parsed = std::from_chars(suffix.data() + separator + 1, end, count);
    return parsed.ec == std::errc{} && parsed.ptr == end ? count : 0;
}

// Only remove files below the configured mount. Never follow a client-supplied directory symlink.
ErrorCode RetireFile(const std::string &root, const std::string &path) {
    const auto relative = std::filesystem::path(path).lexically_relative(root);
    if (root.empty() || relative.empty() || path.find('\0') != std::string::npos) {
        return EC_ERROR;
    }
    int fd = ::open(root.c_str(), O_DIRECTORY | O_CLOEXEC | O_RDONLY);
    if (fd < 0) {
        // Some deployments mount the shared filesystem only on SDK hosts.
        return errno == ENOENT ? EC_OK : EC_IO_ERROR;
    }
    for (const auto &dir : relative.parent_path()) {
        if (dir == "..") {
            ::close(fd);
            return EC_ERROR;
        }
        const int next = ::openat(fd, dir.c_str(), O_DIRECTORY | O_CLOEXEC | O_RDONLY | O_NOFOLLOW);
        const int error = errno;
        ::close(fd);
        if (next < 0) {
            return error == ENOENT ? EC_OK : EC_IO_ERROR;
        }
        fd = next;
    }
    const int result = ::unlinkat(fd, relative.filename().c_str(), 0);
    const int error = errno;
    ::close(fd);
    return result == 0 || error == ENOENT ? EC_OK : EC_IO_ERROR;
}

} // namespace

NfsBackend::NfsBackend(std::shared_ptr<MetricsRegistry> metrics_registry)
    : DataStorageBackend(std::move(metrics_registry)) {}

DataStorageType NfsBackend::GetType() { return DataStorageType::DATA_STORAGE_TYPE_NFS; }

bool NfsBackend::Available() { return IsOpen() && IsAvailable(); }

double NfsBackend::GetStorageUsageRatio(const std::string &trace_id) const { return 0.0; }

ErrorCode NfsBackend::DoOpen(const StorageConfig &storage_config, const std::string &trace_id) {
    if (auto cfg = std::dynamic_pointer_cast<NfsStorageSpec>(storage_config.storage_spec())) {
        spec_ = *cfg;
    } else {
        KVCM_LOG_WARN("unexpected config type, storage config: [%s]", storage_config.ToString().c_str());
        return EC_ERROR;
    }
    KVCM_LOG_INFO("open nfs backend success, config: [%s]", spec_.ToString().c_str());
    SetOpen(true);
    SetAvailable(true);
    return EC_OK;
};

ErrorCode NfsBackend::Close() {
    KVCM_LOG_INFO("close nfs backend");
    SetOpen(false);
    SetAvailable(false);
    return EC_OK;
};

std::vector<std::pair<ErrorCode, DataStorageUri>> NfsBackend::Create(const std::vector<std::string> &keys,
                                                                     size_t size_per_key,
                                                                     const std::string &trace_id,
                                                                     std::function<void()> cb) {
    std::vector<std::pair<ErrorCode, DataStorageUri>> result;
    result.reserve(keys.size());
    const size_t batch_size = std::max(1, spec_.key_count_per_file());
    auto root = spec_.root_path();
    const bool valid_root = IsFilePathValid(root, true);
    if (!root.empty() && root.back() != '/') {
        root += '/';
    }
    for (size_t start = 0; start < keys.size(); start += batch_size) {
        const size_t count = std::min(batch_size, keys.size() - start);
        if (!valid_root || !std::all_of(keys.begin() + start, keys.begin() + start + count, [](const auto &key) {
                return IsFilePathValid(key, false);
            })) {
            result.insert(result.end(), count, {EC_BADARGS, DataStorageUri{}});
            continue;
        }
        DataStorageUri storage_uri;
        storage_uri.SetProtocol(ToString(GetType()));
        storage_uri.SetPath(root + keys[start] + NewFileSuffix(count));
        storage_uri.SetParam("size", std::to_string(size_per_key));
        for (size_t j = 0; j < count; ++j) {
            if (batch_size > 1) {
                storage_uri.SetParam("blkid", std::to_string(j));
            }
            result.push_back({EC_OK, storage_uri});
        }
    }
    if (cb) {
        cb();
    }
    return result;
}

std::vector<ErrorCode> NfsBackend::Delete(const std::vector<DataStorageUri> &storage_uris,
                                          const std::string &trace_id,
                                          std::function<void()> cb) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    std::unordered_map<std::string, std::unordered_set<size_t>> retired;
    for (size_t i = 0; i < storage_uris.size(); ++i) {
        const auto &uri = storage_uris[i];
        const auto &path = uri.GetPath();
        const size_t count = FileBlockCount(path);
        if (count == 0 || uri.GetProtocol() != ToString(GetType())) {
            continue;
        }
        // A packed file can still contain live siblings. Only reclaim a complete set.
        size_t block = count > 1 || uri.HasParam("blkid") ? count : 0;
        uri.GetParamAs("blkid", block);
        if (block >= count) {
            continue;
        }
        if (count > 1) {
            auto &blocks = retired[path];
            if (!blocks.insert(block).second || blocks.size() != count) {
                continue;
            }
        }
        result[i] = RetireFile(spec_.root_path(), path);
    }
    if (cb) {
        cb();
    }
    return result;
}

std::vector<bool> NfsBackend::Exist(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<bool> result(storage_uris.size(), true);
    // not supported yet
    return result;
}
std::vector<ErrorCode> NfsBackend::Lock(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    // not supported yet
    return result;
}
std::vector<ErrorCode> NfsBackend::UnLock(const std::vector<DataStorageUri> &storage_uris) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    // not supported yet
    return result;
}

} // namespace kv_cache_manager
