#pragma once

#include <cstdint>

#include "kv_cache_manager/common/jsonizable.h"
#include "kv_cache_manager/common/logger.h"

namespace kv_cache_manager {

class MetaChannelConfig : public Jsonizable {
public:
    static constexpr uint32_t kDefaultConnectionNum = 1;
    static constexpr uint32_t kDefaultMatchConnectionNum = 0;
    static constexpr uint32_t kMaxConnectionsPerPool = 32;
    static constexpr uint32_t kDefaultCallTimeoutMs = 100;
    static constexpr uint32_t kMaxCallTimeoutMs = 3600 * 1000;

    bool FromRapidValue(const rapidjson::Value &rapid_value) override {
        KVCM_JSON_GET_MACRO(rapid_value, "retry_time", retry_time_);
        KVCM_JSON_GET_MACRO(rapid_value, "connection_timeout", connection_timeout_);
        KVCM_JSON_GET_MACRO(rapid_value, "call_timeout", call_timeout_);
        uint64_t raw_match_conn, raw_default_conn, raw_match_timeout;
        KVCM_JSON_GET_DEFAULT_MACRO(
            rapid_value, "match_connection_num", raw_match_conn, static_cast<uint64_t>(kDefaultMatchConnectionNum));
        KVCM_JSON_GET_DEFAULT_MACRO(
            rapid_value, "default_connection_num", raw_default_conn, static_cast<uint64_t>(kDefaultConnectionNum));
        KVCM_JSON_GET_DEFAULT_MACRO(rapid_value, "match_call_timeout", raw_match_timeout, static_cast<uint64_t>(0));
        if (raw_match_conn > kMaxConnectionsPerPool || raw_default_conn > kMaxConnectionsPerPool) {
            KVCM_LOG_ERROR("match_connection_num or default_connection_num exceeds [%u]", kMaxConnectionsPerPool);
            return false;
        }
        if (raw_match_timeout > kMaxCallTimeoutMs) {
            KVCM_LOG_ERROR("match_call_timeout exceeds [%u ms]", kMaxCallTimeoutMs);
            return false;
        }
        match_connection_num_ = static_cast<uint32_t>(raw_match_conn);
        default_connection_num_ = static_cast<uint32_t>(raw_default_conn);
        match_call_timeout_ = static_cast<uint32_t>(raw_match_timeout);
        return true;
    }

    void ToRapidWriter(rapidjson::Writer<rapidjson::StringBuffer> &writer) const noexcept override {
        Put(writer, "retry_time", retry_time_);
        Put(writer, "connection_timeout", connection_timeout_);
        Put(writer, "call_timeout", call_timeout_);
        Put(writer, "match_connection_num", match_connection_num_);
        Put(writer, "default_connection_num", default_connection_num_);
        Put(writer, "match_call_timeout", match_call_timeout_);
    }

    bool operator==(const MetaChannelConfig &other) const {
        return retry_time_ == other.retry_time_ && connection_timeout_ == other.connection_timeout_ &&
               call_timeout_ == other.call_timeout_ && match_connection_num_ == other.match_connection_num_ &&
               default_connection_num_ == other.default_connection_num_ &&
               match_call_timeout_ == other.match_call_timeout_;
    }
    bool operator!=(const MetaChannelConfig &other) const { return !(*this == other); }

    inline uint32_t retry_time() const { return retry_time_; }
    inline uint32_t connection_timeout() const { return connection_timeout_; }
    inline uint32_t call_timeout() const { return call_timeout_; }
    inline uint32_t match_connection_num() const { return match_connection_num_; }
    inline uint32_t default_connection_num() const { return default_connection_num_; }
    inline uint32_t match_call_timeout() const { return match_call_timeout_; }

    uint32_t effective_match_connection_num() const { return match_connection_num_; }
    uint32_t effective_default_connection_num() const {
        return default_connection_num_ > 0 ? default_connection_num_ : kDefaultConnectionNum;
    }
    uint32_t effective_default_call_timeout() const {
        return call_timeout_ > 0 ? call_timeout_ : kDefaultCallTimeoutMs;
    }
    uint32_t effective_match_call_timeout() const {
        return match_call_timeout_ > 0 ? match_call_timeout_ : effective_default_call_timeout();
    }

private:
    uint32_t retry_time_ = 3;
    uint32_t connection_timeout_ = 1000; // ms
    uint32_t call_timeout_ = kDefaultCallTimeoutMs;
    uint32_t match_connection_num_ = kDefaultMatchConnectionNum;
    uint32_t default_connection_num_ = kDefaultConnectionNum;
    uint32_t match_call_timeout_ = 0;
};

} // namespace kv_cache_manager
