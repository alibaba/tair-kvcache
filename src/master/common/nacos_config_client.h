#pragma once

#include <cstdint>
#include <string>

#include "src/master/common/error_code.h"
#include "src/master/common/standard_uri.h"

namespace kv_cache_manager {

// A version always comes from the same response as its content. An empty
// version denotes create-only, never an unconditional publish.
class NacosConfigClient {
public:
    static constexpr size_t kMaxContentBytes = 100 * 1024;
    enum class Mode {
        ReadWrite,
        ReadOnly
    };
    enum class Confirmation {
        None,
        ExactContent
    };
    struct Record {
        std::string content;
        std::string version;
        int64_t modify_time_ms = 0; // Zero when the server omits modifyTime or returns an invalid value.
        bool temporarily_unavailable = false; // No authoritative response to this GET.
    };

    explicit NacosConfigClient(Mode mode = Mode::ReadWrite) : mode_(mode) {}
    static bool ValidEndpoint(const StandardUri &uri);
    // Use disjoint prefixes in a shared group. The client escapes the prefix
    // and key independently and reserves the key "cas-probe" for initialization.
    // Read-only clients skip the CAS probe and reject writes locally.
    ErrorCode Init(const StandardUri &uri, const std::string &prefix);
    std::string DataId(const std::string &key) const;
    ErrorCode Read(const std::string &key, Record &out) const;
    // Only opt in when the exact content identifies the attempted write or its intended effect.
    ErrorCode CompareExchange(const std::string &key,
                              const std::string &expected,
                              const std::string &value,
                              Confirmation confirmation = Confirmation::None) const;

private:
    ErrorCode ProbeCas() const;

    Mode mode_;
    std::string host_;
    int port_ = 0;
    std::string namespace_id_;
    std::string group_;
    std::string prefix_;
    std::string context_;
};

} // namespace kv_cache_manager
