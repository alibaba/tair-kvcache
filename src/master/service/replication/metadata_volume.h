#pragma once

#include <cerrno>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <sys/stat.h>

namespace kv_cache_manager {

struct MetadataVolume {
    dev_t device = 0;
    uintmax_t capacity = 0;
    uintmax_t available = 0;

    bool Read(std::filesystem::path directory) {
        // A replacement node may not have created its RocksDB root yet.
        if (directory.empty())
            return false;
        std::error_code ec;
        directory = std::filesystem::absolute(directory, ec);
        if (ec)
            return false;
        struct stat info {};
        while (stat(directory.c_str(), &info) != 0) {
            if (errno != ENOENT || !directory.has_relative_path())
                return false;
            directory = directory.parent_path();
        }
        if (!S_ISDIR(info.st_mode))
            return false;
        device = info.st_dev;
        const auto space = std::filesystem::space(directory, ec);
        capacity = space.capacity;
        available = space.available;
        return !ec && capacity != 0 && capacity != std::numeric_limits<uintmax_t>::max() && available <= capacity;
    }
};

} // namespace kv_cache_manager
