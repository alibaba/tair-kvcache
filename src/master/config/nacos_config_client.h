#pragma once

#include <string>

#include "src/master/common/error_code.h"
#include "src/master/common/standard_uri.h"

namespace kv_cache_manager {

// A version always comes from the same response as its content. An empty
// version denotes create-only, never an unconditional publish.
class NacosConfigClient {
public:
    struct Record {
        std::string content;
        std::string version;
    };
    static bool ValidUri(const std::string &uri);
    static constexpr int64_t kDefaultLeaseMs = 30000;
    static bool ValidLease(int64_t ttl_ms, int64_t loop_ms) {
        return ttl_ms >= 20000 && ttl_ms <= 86400000 && loop_ms > 0 && loop_ms <= ttl_ms / 10;
    }
    ErrorCode Init(const StandardUri &uri);
    ErrorCode Read(const std::string &key, Record &out) const;
    ErrorCode CompareExchange(const std::string &key, const std::string &expected, const std::string &value) const;

private:
    std::string host_;
    int port_ = 0;
    std::string namespace_id_;
    std::string group_;
    std::string prefix_;
};

} // namespace kv_cache_manager
