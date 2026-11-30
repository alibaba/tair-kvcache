#include <chrono>
#include <filesystem>
#include <thread>

#include "kv_cache_manager/common/error_code.h"
#include "kv_cache_manager/service/command_line.h"

namespace kv_cache_manager {
class CacheManager;
extern "C" ErrorCode __real__ZN16kv_cache_manager12CacheManager26StartCacheGarbageCollectorEv(CacheManager *);
extern "C" ErrorCode __wrap__ZN16kv_cache_manager12CacheManager26StartCacheGarbageCollectorEv(CacheManager *manager) {
    // Test process working directory is private. Hold recovery or fail the GC start
    // without modifying the production executable or its configuration surface.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::filesystem::exists("hold-promotion") && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (std::filesystem::exists("fail-promotion"))
        return EC_ERROR;
    return __real__ZN16kv_cache_manager12CacheManager26StartCacheGarbageCollectorEv(manager);
}
} // namespace kv_cache_manager

int main(int argc, const char *argv[]) {
    kv_cache_manager::CommandLine command;
    return command.Run(argc, argv);
}
