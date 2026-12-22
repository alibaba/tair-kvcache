#pragma once

#include <algorithm>
#include <chrono>
#include <initializer_list>
#include <shared_mutex>
#include <string>
#include <thread>

#include "src/master/data_storage/data_storage_manager.h"

namespace kv_cache_manager {

// Recovery can return while Open is still running. Wait for the manager to
// publish the backend or schedule its retry, leaving unrelated opens alone.
inline bool WaitForStorageOpens(const DataStorageManager &manager, std::initializer_list<std::string> names) {
    using namespace std::chrono_literals;
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    auto finished = [&] {
        std::shared_lock lock(manager.rw_lock_);
        return std::all_of(names.begin(), names.end(), [&](const auto &name) {
            const auto it = manager.pending_.find(name);
            return it == manager.pending_.end() || !it->second.opening;
        });
    };
    while (!finished()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(10ms);
    }
    return true;
}

} // namespace kv_cache_manager
