#include "src/master/service/restart_lease_file.h"

#include <array>
#include <charconv>
#include <fcntl.h>
#include <fstream>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace kv_cache_manager {
namespace {
constexpr size_t kMaxRecordSize = 4096;
constexpr std::string_view kVersion = "kvcm-restart-lease-v1:";
} // namespace

RestartLeaseFile::~RestartLeaseFile() {
    if (IsOpen()) {
        close(fd_);
    }
}

bool RestartLeaseFile::Open(const std::string &path) {
    std::ifstream boot_id_file("/proc/sys/kernel/random/boot_id");
    std::string boot_id;
    if (!std::getline(boot_id_file, boot_id) || boot_id.size() != 36) {
        return false;
    }
    const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
    if (fd < 0) {
        return false;
    }
    struct stat info {};
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_nlink != 1 || info.st_uid != geteuid() ||
        (info.st_mode & (S_IRWXG | S_IRWXO)) || flock(fd, LOCK_EX | LOCK_NB) != 0) {
        close(fd);
        return false;
    }
    std::array<char, kVersion.size()> version;
    const auto size = pread(fd, version.data(), version.size(), 0);
    if (size < 0 || (size > 0 && std::string_view(version.data(), size) != kVersion)) {
        close(fd);
        return false;
    }
    fd_ = fd;
    identity_ = std::string(kVersion) + boot_id + ":" + std::to_string(info.st_dev) + ":" + std::to_string(info.st_ino);
    return true;
}

bool RestartLeaseFile::Read(std::string &key, std::string &owner, uint64_t &epoch) const {
    if (!IsOpen()) {
        return false;
    }
    std::array<char, kMaxRecordSize> buffer;
    const auto size = pread(fd_, buffer.data(), buffer.size(), 0);
    if (size <= 0 || static_cast<size_t>(size) == buffer.size()) {
        return false;
    }
    std::string_view record(buffer.data(), size);
    const auto prefix = identity_ + "\n";
    if (!record.starts_with(prefix) || record.back() != '\n') {
        return false;
    }
    record.remove_prefix(prefix.size());
    if (record.empty()) {
        return false;
    }
    record.remove_suffix(1);
    const auto key_end = record.find('\n');
    const auto owner_end = key_end == std::string_view::npos ? key_end : record.find('\n', key_end + 1);
    if (owner_end == std::string_view::npos || key_end == 0 || owner_end == key_end + 1) {
        return false;
    }
    const auto epoch_text = record.substr(owner_end + 1);
    uint64_t parsed_epoch = 0;
    const auto result = std::from_chars(epoch_text.data(), epoch_text.data() + epoch_text.size(), parsed_epoch);
    if (result.ec != std::errc{} || result.ptr != epoch_text.data() + epoch_text.size() || parsed_epoch == 0) {
        return false;
    }
    key = record.substr(0, key_end);
    owner = record.substr(key_end + 1, owner_end - key_end - 1);
    epoch = parsed_epoch;
    return true;
}

bool RestartLeaseFile::Write(const std::string &key, const std::string &owner, uint64_t epoch) const {
    if (!IsOpen() || key.empty() || key.find('\n') != std::string::npos || owner.empty() ||
        owner.find('\n') != std::string::npos || epoch == 0) {
        return false;
    }
    const auto record = identity_ + "\n" + key + "\n" + owner + "\n" + std::to_string(epoch) + "\n";
    if (record.size() >= kMaxRecordSize || ftruncate(fd_, 0) != 0) {
        return false;
    }
    return pwrite(fd_, record.data(), record.size(), 0) == static_cast<ssize_t>(record.size());
}

} // namespace kv_cache_manager
