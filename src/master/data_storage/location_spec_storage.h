#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace kv_cache_manager {

struct LocationSpecEntry {
    uint32_t name_id;
    std::string uri;
    bool operator==(const LocationSpecEntry &other) const noexcept {
        return name_id == other.name_id && uri == other.uri;
    }
};

inline size_t EstimateStringPayloadCharge(const std::string &value) noexcept {
    static const size_t inline_capacity = std::string().capacity();
    return value.capacity() > inline_capacity ? value.capacity() + 1 : value.size();
}

class LocationSpecStorage {
public:
    virtual ~LocationSpecStorage() = default;
    virtual size_t SpecCount() const noexcept = 0;
    virtual uint32_t SpecNameId(size_t index) const noexcept = 0;
    virtual void AppendSpecUri(size_t index, std::string &out) const = 0;
    virtual std::string_view SpecUriView(size_t index, std::string &scratch) const {
        scratch.clear();
        AppendSpecUri(index, scratch);
        return scratch;
    }
    // Successful reads must match a valid URI. The host view borrows this storage
    // and is available only when GetHostName() and GetHostPort() agree.
    virtual bool TryGetSpecHostName(size_t index, std::string_view &out_host) const noexcept { return false; }
    virtual bool TryGetSpecSize(size_t index, uint64_t &out_size) const noexcept { return false; }
    virtual bool TryGetSpecUriSize(size_t index, size_t &out_size) const noexcept { return false; }
    virtual bool TryHasSpecParam(size_t index, std::string_view key, bool &out_has_param) const noexcept {
        return false;
    }
    virtual size_t EstimateMemUsage() const noexcept = 0;
};

std::shared_ptr<const LocationSpecStorage> CreateLocationSpecStorage(std::vector<LocationSpecEntry> &&entries);

// The selected extension returns nullptr for unsupported entries.
std::shared_ptr<const LocationSpecStorage>
CreateLocationSpecStorageExtension(const std::vector<LocationSpecEntry> &entries);

} // namespace kv_cache_manager
