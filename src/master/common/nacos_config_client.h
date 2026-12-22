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
    static bool ValidEndpoint(const StandardUri &uri);
    // Use disjoint prefixes in a shared group. The client escapes the prefix
    // and key independently and reserves the key "cas-probe" for initialization.
    ErrorCode Init(const StandardUri &uri, const std::string &prefix);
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
