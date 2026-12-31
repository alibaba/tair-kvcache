#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace kv_cache_manager {

bool IsKubernetesEnvironment();

// The smallest visible finite hard limit, in bytes. No fallback to host RAM.
// Tests can supply a synthetic root containing proc/self and the mounts.
std::optional<uint64_t> DetectCgroupMemoryLimit(const std::string &root = "/");

// When the controller is hidden, also check for a container-scoped /proc/meminfo.
std::optional<uint64_t> DetectContainerMemoryLimit(uint64_t mem_total_bytes, const std::string &root = "/");

} // namespace kv_cache_manager
