#pragma once

#include <cstdint>
#include <string>

namespace kv_cache_manager {

// The record and the process-lifetime lock share one host-local inode.
class RestartLeaseFile {
public:
    RestartLeaseFile() = default;
    ~RestartLeaseFile();
    RestartLeaseFile(const RestartLeaseFile &) = delete;
    RestartLeaseFile &operator=(const RestartLeaseFile &) = delete;

    bool Open(const std::string &path);
    bool Read(std::string &key, std::string &owner, uint64_t &epoch) const;
    bool Write(const std::string &key, const std::string &owner, uint64_t epoch) const;
    bool IsOpen() const { return fd_ >= 0; }

private:
    int fd_ = -1;
    std::string identity_;
};

} // namespace kv_cache_manager
