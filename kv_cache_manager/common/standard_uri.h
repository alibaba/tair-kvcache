#pragma once

#include <charconv>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <utility>

namespace kv_cache_manager {

class StandardUri {
public:
    StandardUri() = default;
    explicit StandardUri(std::string_view uri);

public:
    bool Parse(std::string_view uri);
    std::string ToUriString() const;
    // Serialize the URI as if one new query parameter had been inserted,
    // without cloning/mutating the parameter map. The output keeps the same
    // sorted canonical form as SetParam() followed by ToUriString().
    std::string ToUriStringWithExtraParam(const std::string &key, const std::string &value) const;

    bool Valid() const { return !protocol_.empty(); }
    const std::string &GetProtocol() const { return protocol_; }
    const std::string &GetUserInfo() const { return user_info_; }
    const std::string &GetHostName() const { return hostname_; }
    int64_t GetPort() const { return port_; }
    // Returns "hostname:port" if port > 0, otherwise just "hostname".
    std::string GetHostPort() const {
        if (port_ > 0) {
            return hostname_ + ":" + std::to_string(port_);
        }
        return hostname_;
    }
    bool HasParam(const std::string &key) const { return params_.find(key) != params_.end(); }
    bool HasParamWithPrefix(const std::string &prefix) const {
        if (prefix.empty()) {
            return false;
        }
        const auto it = params_.lower_bound(prefix);
        return it != params_.end() && it->first.compare(0, prefix.size(), prefix) == 0;
    }
    const std::string &GetPath() const { return path_; }
    std::string GetParam(const std::string &key) const;
    template <typename T>
    void GetParamAs(const std::string &key, T &t) const {
        const std::map<std::string, std::string>::const_iterator it = params_.find(key);
        if (it != params_.end()) {
            ParseParamValue(it->second, t);
        }
    }

    void SetProtocol(const std::string &protocol) { protocol_ = protocol; }
    void SetUserInfo(const std::string &user_info) { user_info_ = user_info; }
    void SetHostName(const std::string &hostname) { hostname_ = hostname; }
    void SetPort(int64_t port) { port_ = port; }
    void SetPath(const std::string &path) { path_ = path; }
    void SetParam(const std::string &key, const std::string &value);

public:
    static StandardUri FromUri(const std::string &source);
    static std::string ToUri(const StandardUri &source);

    // Host extraction requires a valid URI. The returned hostname borrows from uri and must not outlive it.
    static bool ExtractHostName(std::string_view uri, std::string_view &hostname);
    static bool ExtractHostName(const char *uri, std::string_view &hostname) {
        return ExtractHostName(uri ? std::string_view(uri) : std::string_view{}, hostname);
    }
    static bool ExtractHostName(const std::string &&, std::string_view &) = delete;
    // Matches GetHostPort() without a Valid() check: accepts an empty protocol and returns {"", 0} on parse failure.
    // The returned hostname view borrows from uri and must not outlive it.
    static std::pair<std::string_view, int64_t> ExtractHostPortOrEmpty(std::string_view uri);
    static std::pair<std::string_view, int64_t> ExtractHostPortOrEmpty(const char *uri) {
        return ExtractHostPortOrEmpty(uri ? std::string_view(uri) : std::string_view{});
    }
    static std::pair<std::string_view, int64_t> ExtractHostPortOrEmpty(const std::string &&) = delete;

    // Matches Parse followed by GetParamAs, including when the protocol is empty.
    template <typename T>
    static void ExtractParamAs(std::string_view uri, std::string_view key, T &out) {
        ParseParamValue(ExtractParam(uri, key), out);
    }

    // Matches Parse + Valid() check followed by GetParamAs (requires non-empty protocol).
    template <typename T>
    static void ExtractValidParamAs(std::string_view uri, std::string_view key, T &out) {
        ParseParamValue(ExtractValidParam(uri, key), out);
    }

private:
    static std::string_view ExtractParam(std::string_view uri, std::string_view key);
    static std::string_view ExtractValidParam(std::string_view uri, std::string_view key);
    template <typename T>
    static void ParseParamValue(std::string_view value, T &out) {
        if (value.empty()) {
            return;
        }
        T result;
        const char *end = value.data() + value.size();
        const std::from_chars_result parsed = std::from_chars(value.data(), end, result);
        if (parsed.ec == std::errc{} && parsed.ptr == end) {
            out = result;
        }
    }

private:
    std::string protocol_;
    std::string user_info_;
    std::string hostname_;
    int64_t port_ = 0;
    std::string path_;
    std::map<std::string, std::string> params_;
};

} // namespace kv_cache_manager
