#include "kv_cache_manager/common/standard_uri.h"

#include <cstring>

namespace kv_cache_manager {

namespace {

// Consume the authority and leave the path and query in uri.
bool ParseAuthority(std::string_view &uri,
                    std::string_view &protocol,
                    std::string_view &user_info,
                    std::string_view &hostname,
                    int64_t &port) {
    protocol = {};
    user_info = {};
    hostname = {};
    port = 0;
    const char *const data = uri.data();
    const size_t len = uri.size();
    const char *const end = data + len;

    // Locate "://" in a single linear scan.
    const char *p = data;
    const char *scheme_end = nullptr;
    while (p + 2 < end) {
        if (p[0] == ':' && p[1] == '/' && p[2] == '/') {
            scheme_end = p;
            break;
        }
        ++p;
    }
    if (scheme_end == nullptr) {
        return false;
    }
    protocol = std::string_view(data, static_cast<size_t>(scheme_end - data));

    // Scan authority up to '/' or '?' while locating '@' and ':' in one pass.
    const char *const auth_start = scheme_end + 3;
    const char *at_pos = nullptr;
    const char *colon_pos = nullptr;
    p = auth_start;
    while (p < end && *p != '/' && *p != '?') {
        if (*p == '@' && at_pos == nullptr) {
            at_pos = p;
            colon_pos = nullptr; // any ':' in user_info precedes '@'
        } else if (*p == ':' && colon_pos == nullptr) {
            colon_pos = p;
        }
        ++p;
    }
    const char *const auth_end = p;
    uri = std::string_view(auth_end, static_cast<size_t>(end - auth_end));

    const char *host_start = auth_start;
    if (at_pos != nullptr) {
        user_info = std::string_view(auth_start, static_cast<size_t>(at_pos - auth_start));
        host_start = at_pos + 1;
    }
    if (colon_pos == nullptr) {
        hostname = std::string_view(host_start, static_cast<size_t>(auth_end - host_start));
        return true;
    }
    hostname = std::string_view(host_start, static_cast<size_t>(colon_pos - host_start));
    const char *const port_start = colon_pos + 1;
    if (port_start >= auth_end || *port_start == '-') {
        return false;
    }
    const std::from_chars_result parsed = std::from_chars(port_start, auth_end, port);
    return parsed.ec == std::errc{} && parsed.ptr == auth_end;
}

// Return the first field and consume it along with its delimiter, if present.
std::string_view ConsumeField(std::string_view &text, char delimiter) {
    const size_t end = text.find(delimiter);
    const std::string_view field = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    return field;
}

} // namespace

StandardUri::StandardUri(std::string_view uri) { Parse(uri); }
std::string StandardUri::GetParam(const std::string &key) const {
    auto it = params_.find(key);
    return it == params_.end() ? "" : it->second;
}

void StandardUri::SetParam(const std::string &key, const std::string &value) { params_[key] = value; }

bool StandardUri::Parse(std::string_view uri) {
    std::string_view protocol;
    std::string_view user_info;
    std::string_view hostname;
    int64_t port = 0;
    params_.clear();
    if (!ParseAuthority(uri, protocol, user_info, hostname, port)) {
        protocol_.clear();
        user_info_.clear();
        hostname_.clear();
        port_ = 0;
        path_.clear();
        return false;
    }
    protocol_ = protocol;
    user_info_ = user_info;
    hostname_ = hostname;
    port_ = port;
    path_ = ConsumeField(uri, '?');
    while (!uri.empty()) {
        std::string_view value = ConsumeField(uri, '&');
        const std::string_view key = ConsumeField(value, '=');
        params_[std::string(key)] = value;
    }
    return true;
}

bool StandardUri::ExtractHostName(std::string_view uri, std::string_view &hostname) {
    std::string_view protocol;
    std::string_view user_info;
    std::string_view parsed_hostname;
    int64_t port = 0;
    if (!ParseAuthority(uri, protocol, user_info, parsed_hostname, port) || protocol.empty()) {
        return false;
    }
    hostname = parsed_hostname;
    return true;
}

std::pair<std::string_view, int64_t> StandardUri::ExtractHostPortOrEmpty(std::string_view uri) {
    std::string_view protocol;
    std::string_view user_info;
    std::string_view hostname;
    int64_t port = 0;
    if (!ParseAuthority(uri, protocol, user_info, hostname, port)) {
        return {};
    }
    return {hostname, port};
}

namespace {
std::string_view ScanQueryParam(std::string_view uri, std::string_view key) {
    const char *p = uri.data();
    const char *const end = p + uri.size();
    while (p < end && *p != '?') {
        ++p;
    }
    if (p == end) {
        return {};
    }
    ++p; // skip '?'

    const char *const key_data = key.data();
    const size_t key_len = key.size();
    std::string_view last_value;
    while (p < end) {
        const char *const field_start = p;
        const char *eq = nullptr;
        while (p < end && *p != '&') {
            if (eq == nullptr && *p == '=') {
                eq = p;
            }
            ++p;
        }
        const char *const field_end = p;
        if (p < end) {
            ++p; // skip '&'
        }
        if (eq != nullptr) {
            if (static_cast<size_t>(eq - field_start) == key_len &&
                (key_len == 0 || std::memcmp(field_start, key_data, key_len) == 0)) {
                last_value = std::string_view(eq + 1, static_cast<size_t>(field_end - (eq + 1)));
            }
        } else {
            if (static_cast<size_t>(field_end - field_start) == key_len &&
                (key_len == 0 || std::memcmp(field_start, key_data, key_len) == 0)) {
                last_value = std::string_view{};
            }
        }
    }
    return last_value;
}
} // namespace

std::string_view StandardUri::ExtractParam(std::string_view uri, std::string_view key) {
    std::string_view protocol;
    std::string_view user_info;
    std::string_view hostname;
    int64_t port = 0;
    if (!ParseAuthority(uri, protocol, user_info, hostname, port)) {
        return {};
    }
    return ScanQueryParam(uri, key);
}

std::string_view StandardUri::ExtractValidParam(std::string_view uri, std::string_view key) {
    std::string_view protocol;
    std::string_view user_info;
    std::string_view hostname;
    int64_t port = 0;
    if (!ParseAuthority(uri, protocol, user_info, hostname, port) || protocol.empty()) {
        return {};
    }
    return ScanQueryParam(uri, key);
}

std::string StandardUri::ToUriString() const {
    if (!Valid()) {
        return "";
    }
    size_t estimated_size = protocol_.size() + user_info_.size() + hostname_.size() + path_.size() + 16;
    for (const auto &[param_key, param_value] : params_) {
        estimated_size += param_key.size() + param_value.size() + 2;
    }
    std::string result;
    result.reserve(estimated_size);
    result.append(protocol_).append("://");
    if (!user_info_.empty()) {
        result.append(user_info_).push_back('@');
    }
    result.append(hostname_);
    if (port_ > 0) {
        char port_buf[32];
        const auto [ptr, ec] = std::to_chars(port_buf, port_buf + sizeof(port_buf), port_);
        if (ec == std::errc{}) {
            result.push_back(':');
            result.append(port_buf, static_cast<size_t>(ptr - port_buf));
        }
    }
    if (!path_.empty()) {
        result.append(path_);
    }
    if (!params_.empty()) {
        result.push_back('?');
        bool first = true;
        for (const auto &[param_key, param_value] : params_) {
            if (!first) {
                result.push_back('&');
            }
            result.append(param_key).push_back('=');
            result.append(param_value);
            first = false;
        }
    }
    return result;
}

std::string StandardUri::ToUriStringWithExtraParam(const std::string &key, const std::string &value) const {
    if (!Valid() || key.empty() || HasParam(key)) {
        return "";
    }

    size_t estimated_size =
        protocol_.size() + user_info_.size() + hostname_.size() + path_.size() + key.size() + value.size() + 8;
    for (const auto &[param_key, param_value] : params_) {
        estimated_size += param_key.size() + param_value.size() + 2;
    }
    std::string result;
    result.reserve(estimated_size);
    result.append(protocol_).append("://");
    if (!user_info_.empty()) {
        result.append(user_info_).push_back('@');
    }
    result.append(hostname_);
    if (port_ > 0) {
        result.push_back(':');
        result.append(std::to_string(port_));
    }
    result.append(path_);
    result.push_back('?');

    bool first = true;
    bool extra_written = false;
    auto append_param = [&result, &first](const std::string &param_key, const std::string &param_value) {
        if (!first) {
            result.push_back('&');
        }
        result.append(param_key).push_back('=');
        result.append(param_value);
        first = false;
    };
    for (const auto &[param_key, param_value] : params_) {
        if (!extra_written && key < param_key) {
            append_param(key, value);
            extra_written = true;
        }
        append_param(param_key, param_value);
    }
    if (!extra_written) {
        append_param(key, value);
    }
    return result;
}

StandardUri StandardUri::FromUri(const std::string &source) {
    StandardUri result;
    if (!result.Parse(source)) {
        return {};
    }
    return result;
}

std::string StandardUri::ToUri(const StandardUri &source) { return source.ToUriString(); }

} // namespace kv_cache_manager
