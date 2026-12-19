#include "src/master/data_storage/file_allocation.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <random>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#include "src/master/common/string_util.h"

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
    return parsed.ec == std::errc{} && parsed.ptr == end && count <= std::numeric_limits<int32_t>::max() ? count : 0;
}

struct RetiredBlock {
    size_t index;
    size_t id;
};

ErrorCode UnlinkFile(int dir, const std::string &name) {
    return ::unlinkat(dir, name.c_str(), 0) == 0 || errno == ENOENT ? EC_OK : EC_IO_ERROR;
}

// Keep one byte per block next to the unique allocation so a retry or a new primary
// can finish a partial retirement. Never truncate the marker on a failed unlink.
ErrorCode
RetirePackedFile(int dir, const std::string &name, int marker, size_t count, const std::vector<RetiredBlock> &blocks) {
    struct stat info {};
    if (::fstat(marker, &info) != 0 || !S_ISREG(info.st_mode) || info.st_nlink != 1 || info.st_uid != ::geteuid() ||
        ::flock(marker, LOCK_EX) != 0) {
        return EC_IO_ERROR;
    }
    if (::fstatat(dir, name.c_str(), &info, AT_SYMLINK_NOFOLLOW) != 0) {
        return errno == ENOENT ? EC_OK : EC_IO_ERROR;
    }
    for (const auto &block : blocks) {
        if (::pwrite(marker, "1", 1, block.id) != 1) {
            return EC_IO_ERROR;
        }
    }
    std::array<char, 4096> buffer;
    for (size_t offset = 0; offset < count;) {
        const size_t size = std::min(count - offset, buffer.size());
        const auto n = ::pread(marker, buffer.data(), size, offset);
        if (n < 0) {
            return EC_IO_ERROR;
        }
        if (n == 0 || !std::all_of(buffer.begin(), buffer.begin() + n, [](char c) { return c == '1'; })) {
            return ::fdatasync(marker) == 0 ? EC_PARTIAL_OK : EC_IO_ERROR;
        }
        offset += n;
    }
    return UnlinkFile(dir, name);
}

// Only remove files below the configured mount. Never follow a client-supplied directory symlink.
ErrorCode RetireFile(const std::string &root, const std::string &path, const std::vector<RetiredBlock> &blocks) {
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
    const std::string name = relative.filename();
    const size_t count = FileBlockCount(name);
    ErrorCode result = EC_IO_ERROR;
    if (count == 1) {
        result = UnlinkFile(fd, name);
    } else {
        const std::string marker_name = name + ".retired";
        const int marker =
            ::openat(fd, marker_name.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
        if (marker >= 0) {
            result = RetirePackedFile(fd, name, marker, count, blocks);
            if (result == EC_OK) {
                result = UnlinkFile(fd, marker_name);
            }
            ::close(marker);
        }
    }
    ::close(fd);
    return result;
}

} // namespace

DataStorageCreateResult AllocateStorageFiles(DataStorageType type,
                                             std::string root,
                                             int32_t keys_per_file,
                                             const std::vector<std::string> &keys,
                                             size_t size_per_key) {
    DataStorageCreateResult result;
    result.reserve(keys.size());
    const size_t batch_size = std::max(1, keys_per_file);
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
        storage_uri.SetProtocol(ToString(type));
        storage_uri.SetPath(root + keys[start] + NewFileSuffix(count));
        storage_uri.SetParam("size", std::to_string(size_per_key));
        for (size_t j = 0; j < count; ++j) {
            if (batch_size > 1) {
                storage_uri.SetParam("blkid", std::to_string(j));
            }
            result.push_back({EC_OK, storage_uri});
        }
    }
    return result;
}

std::vector<ErrorCode>
RetireStorageFiles(DataStorageType type, const std::string &root, const std::vector<DataStorageUri> &storage_uris) {
    std::vector<ErrorCode> result(storage_uris.size(), EC_OK);
    std::unordered_map<std::string, std::vector<RetiredBlock>> packed;
    for (size_t i = 0; i < storage_uris.size(); ++i) {
        const auto &uri = storage_uris[i];
        const auto &path = uri.GetPath();
        const size_t count = FileBlockCount(path);
        if (count == 0 || uri.GetProtocol() != ToString(type)) {
            continue;
        }
        size_t block = count > 1 || uri.HasParam("blkid") ? count : 0;
        uri.GetParamAs("blkid", block);
        if (block >= count) {
            result[i] = EC_BADARGS;
            continue;
        }
        if (count > 1) {
            packed[path].push_back({i, block});
        } else {
            result[i] = RetireFile(root, path, {});
        }
    }
    for (const auto &[path, blocks] : packed) {
        const auto ec = RetireFile(root, path, blocks);
        for (const auto &block : blocks) {
            // A durably retired block is a successful delete even while siblings keep the file alive.
            result[block.index] = ec == EC_PARTIAL_OK ? EC_OK : ec;
        }
    }
    return result;
}

} // namespace kv_cache_manager
