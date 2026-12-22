#pragma once

#include <string>

#include "src/master/common/error_code.h"
#include "src/master/common/standard_uri.h"

namespace kv_cache_manager {

// A version always comes from the same response as its content. An empty
// version denotes create-only, never an unconditional publish.
class NacosConfigClient {
public:
    static constexpr size_t kMaxContentBytes = 100 * 1024;
    struct Record {
        std::string content;
        std::string version;
    };
    static bool
    CheckConfig(const std::string &coordination, const std::string &registry, int64_t ttl_ms, int64_t loop_ms);
    ErrorCode Init(const StandardUri &uri);
    ErrorCode Read(const std::string &key, Record &out) const;
    ErrorCode CompareExchange(const std::string &key, const std::string &expected, const std::string &value) const;

private:
    std::string host_;
    int port_ = 0;
    std::string namespace_id_;
    std::string group_;
    std::string prefix_;
    std::string context_;
};

} // namespace kv_cache_manager
