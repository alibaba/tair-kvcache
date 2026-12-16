#include "kv_cache_manager/common/standard_uri.h"

#include <charconv>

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
    const size_t scheme_end = uri.find("://");
    if (scheme_end == std::string_view::npos) {
        return false;
    }
    protocol = uri.substr(0, scheme_end);
    uri.remove_prefix(scheme_end + 3);
    std::string_view host_port = uri.substr(0, uri.find_first_of("/?"));
    uri.remove_prefix(host_port.size());
    const size_t at = host_port.find('@');
    if (at != std::string_view::npos) {
        user_info = host_port.substr(0, at);
        host_port.remove_prefix(at + 1);
    }

    const size_t colon = host_port.find(':');
    hostname = host_port.substr(0, colon);
    if (colon == std::string_view::npos) {
        return true;
    }
    const std::string_view port_str = host_port.substr(colon + 1);
    if (port_str.empty() || port_str.front() == '-') {
        return false;
    }
    const char *end = port_str.data() + port_str.size();
    const std::from_chars_result parsed = std::from_chars(port_str.data(), end, port);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

// Return the first field and consume it along with its delimiter, if present.
std::string_view ConsumeField(std::string_view &text, char delimiter) {
    const size_t end = text.find(delimiter);
    const std::string_view field = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 1);
    return field;
}

std::string_view ScanQueryParam(std::string_view uri, std::string_view key) {
    const size_t query_start = uri.find('?');
    if (query_start == std::string_view::npos) {
        return {};
    }
    uri.remove_prefix(query_start + 1);
    std::string_view last_value;
    while (!uri.empty()) {
        std::string_view value = ConsumeField(uri, '&');
        if (ConsumeField(value, '=') == key) {
            last_value = value;
        }
    }
    return last_value;
}

std::string FormatUri(const std::string &protocol,
                      const std::string &user_info,
                      const std::string &hostname,
                      int64_t port,
                      const std::string &path,
                      const std::map<std::string, std::string> &params,
                      const std::string *extra_key,
                      const std::string *extra_value) {
    const bool has_extra = extra_key != nullptr;
    size_t estimated_size = protocol.size() + user_info.size() + hostname.size() + path.size() + 24;
    if (has_extra) {
        estimated_size += extra_key->size() + extra_value->size() + 2;
    }
    for (const auto &[param_key, param_value] : params) {
        estimated_size += param_key.size() + param_value.size() + 2;
    }
    std::string result;
    result.reserve(estimated_size);
    result.append(protocol).append("://");
    if (!user_info.empty()) {
        result.append(user_info).push_back('@');
    }
    result.append(hostname);
    if (port > 0) {
        result.push_back(':');
        result.append(std::to_string(port));
    }
    if (!path.empty()) {
        result.append(path);
    }
    if (!params.empty() || has_extra) {
        result.push_back('?');
        bool first = true;
        bool extra_written = !has_extra;
        auto append_param = [&result, &first](const std::string &param_key, const std::string &param_value) {
            if (!first) {
                result.push_back('&');
            }
            result.append(param_key).push_back('=');
            result.append(param_value);
            first = false;
        };
        for (const auto &[param_key, param_value] : params) {
            if (!extra_written && *extra_key < param_key) {
                append_param(*extra_key, *extra_value);
                extra_written = true;
            }
            append_param(param_key, param_value);
        }
        if (!extra_written) {
            append_param(*extra_key, *extra_value);
        }
    }
    return result;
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
    return FormatUri(protocol_, user_info_, hostname_, port_, path_, params_, nullptr, nullptr);
}

std::string StandardUri::ToUriStringWithExtraParam(const std::string &key, const std::string &value) const {
    if (!Valid() || key.empty() || HasParam(key)) {
        return "";
    }
    return FormatUri(protocol_, user_info_, hostname_, port_, path_, params_, &key, &value);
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
