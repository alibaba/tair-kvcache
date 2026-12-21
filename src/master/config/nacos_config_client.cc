#include "src/master/config/nacos_config_client.h"

#include <httplib.h>
#include <rapidjson/document.h>
#include <sstream>

#include "src/master/common/logger.h"

namespace kv_cache_manager {
namespace {
// Escape separators as well as unsupported Data ID bytes to keep the mapping injective.
std::string Encode(const std::string &key) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string id;
    for (unsigned char c : key) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') {
            id += c;
        } else {
            id += '.';
            id += hex[c >> 4];
            id += hex[c & 15];
        }
    }
    return id;
}

void Configure(httplib::Client &client) {
    client.set_connection_timeout(1);
    client.set_read_timeout(2);
    client.set_write_timeout(2);
    client.set_max_timeout(2500);
    client.set_follow_location(false);
}

bool ValidVersion(const std::string &version) {
    return version.size() == 32 && version.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos;
}

bool ValidUri(const std::string &uri) {
    const auto query = uri.find('?');
    if (query == std::string::npos || uri.find('@') != std::string::npos) {
        return false;
    }
    std::istringstream params(uri.substr(query + 1));
    std::string param;
    while (std::getline(params, param, '&')) {
        const auto key = param.substr(0, param.find('='));
        if (key != "group" && key != "cluster_name" && key != "namespace_id") {
            return false;
        }
    }
    const StandardUri parsed(uri);
    return parsed.GetProtocol() == "nacos" && !parsed.GetHostName().empty() && parsed.GetPort() > 0 &&
           parsed.GetPort() <= 65535 && parsed.GetUserInfo().empty() && !parsed.GetParam("cluster_name").empty() &&
           !parsed.GetParam("group").empty() && (parsed.GetPath().empty() || parsed.GetPath() == "/");
}

} // namespace

bool NacosConfigClient::CheckConfig(const std::string &coordination,
                                    const std::string &registry,
                                    int64_t ttl_ms,
                                    int64_t loop_ms) {
    const auto check = [](const std::string &uri, const char *key) {
        if (ValidUri(uri)) {
            return true;
        }
        fprintf(stderr,
                "Invalid Nacos URI for %s, expected nacos://host:port?group=...&cluster_name=... "
                "with optional namespace_id\n",
                key);
        return false;
    };
    if (!check(coordination, "kvcm.coordination.uri") || !check(registry, "kvcm.registry_storage.uri")) {
        return false;
    }
    constexpr int64_t min_lease_ms = 30000;
    if (ttl_ms < min_lease_ms || ttl_ms > 86400000 || loop_ms <= 0 || loop_ms > ttl_ms / 10) {
        fprintf(stderr,
                "Invalid Nacos lease_ms=%ld loop_interval_ms=%ld, require %ld <= lease_ms <= 86400000 "
                "and 0 < loop_interval_ms <= lease_ms/10\n",
                ttl_ms,
                loop_ms,
                min_lease_ms);
        return false;
    }
    return true;
}

ErrorCode NacosConfigClient::Init(const StandardUri &uri) {
    if (!ValidUri(uri.ToUriString())) {
        return EC_BADARGS;
    }
    host_ = uri.GetHostName();
    group_ = uri.GetParam("group");
    namespace_id_ = uri.GetParam("namespace_id");
    if (namespace_id_ == "public") {
        namespace_id_.clear();
    }
    const auto cluster = uri.GetParam("cluster_name");
    port_ = static_cast<int>(uri.GetPort());
    prefix_ = "kvcm-" + std::to_string(cluster.size()) + "-" + Encode(cluster) + "-";
    context_ = "endpoint=" + host_ + ":" + std::to_string(port_) + " cluster=" + cluster +
               " namespace=" + (namespace_id_.empty() ? "public" : namespace_id_) + " group=" + group_;
    // Some gateways silently strip casMd5. Test a deliberately wrong token
    // on a dedicated record before allowing writes to a lease or registry.
    constexpr char probe[] = "cas-probe";
    Record row;
    auto ec = Read(probe, row);
    if (ec == EC_NOENT) {
        ec = CompareExchange(probe, "", "v1");
        if (ec != EC_OK && ec != EC_MISMATCH) {
            return ec;
        }
        ec = Read(probe, row);
    }
    if (ec != EC_OK) {
        return ec;
    }
    if (row.content != "v1") {
        KVCM_LOG_ERROR(
            "Nacos CAS probe has unexpected content %s dataId=%scas-probe", context_.c_str(), prefix_.c_str());
        return EC_CONFIG_ERROR;
    }
    auto wrong = row.version;
    wrong.front() = wrong.front() == '0' ? '1' : '0';
    ec = CompareExchange(probe, wrong, "unsupported");
    if (ec == EC_OK) {
        KVCM_LOG_ERROR(
            "Nacos CAS probe accepted wrong version %s dataId=%scas-probe", context_.c_str(), prefix_.c_str());
        return EC_CONFIG_ERROR;
    }
    return ec == EC_MISMATCH ? EC_OK : ec;
}

ErrorCode NacosConfigClient::Read(const std::string &key, Record &out) const {
    out = {};
    const auto id = prefix_ + Encode(key);
    if (key.empty() || id.size() > 255) {
        KVCM_INTERVAL_LOG_WARN(
            30, "Invalid Nacos GET %s dataId=%s length=%zu", context_.c_str(), id.c_str(), id.size());
        return EC_BADARGS;
    }
    httplib::Client client(host_, port_);
    Configure(client);
    // Ordinary config queries can still report a cache miss immediately after
    // publication. Read the persisted detail, including the server's CAS token.
    const httplib::Params params{{"show", "all"}, {"group", group_}, {"tenant", namespace_id_}, {"dataId", id}};
    auto result = client.Get("/nacos/v1/cs/configs", params, httplib::Headers{});
    if (!result || result->status != 200) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Nacos GET failed %s dataId=%s http=%d transport=%s",
                               context_.c_str(),
                               id.c_str(),
                               result ? result->status : 0,
                               httplib::to_string(result.error()).c_str());
        return EC_IO_ERROR;
    }
    if (result->body.empty() && result->get_header_value("Content-Length") == "0" &&
        result->get_header_value("Content-Type").find("application/json") == 0) {
        return EC_NOENT;
    }
    rapidjson::Document doc;
    doc.Parse(result->body.data(), result->body.size());
    if (!doc.IsObject() || !doc.HasMember("dataId") || !doc["dataId"].IsString() || doc["dataId"].GetString() != id ||
        !doc.HasMember("group") || !doc["group"].IsString() || doc["group"].GetString() != group_ ||
        !doc.HasMember("md5") || !doc["md5"].IsString() || !ValidVersion(doc["md5"].GetString()) ||
        !doc.HasMember("content") || !doc["content"].IsString()) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Invalid Nacos GET detail %s dataId=%s bytes=%zu parse_error=%d",
                               context_.c_str(),
                               id.c_str(),
                               result->body.size(),
                               doc.GetParseError());
        return EC_IO_ERROR;
    }
    out.content.assign(doc["content"].GetString(), doc["content"].GetStringLength());
    out.version = doc["md5"].GetString();
    return EC_OK;
}

ErrorCode NacosConfigClient::CompareExchange(const std::string &key,
                                             const std::string &expected,
                                             const std::string &value) const {
    const auto id = prefix_ + Encode(key);
    constexpr size_t limit = 100 * 1024;
    if (value.size() > limit) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Nacos config exceeds capacity %s dataId=%s bytes=%zu limit=%zu",
                               context_.c_str(),
                               id.c_str(),
                               value.size(),
                               limit);
        return EC_BADARGS;
    }
    if (key.empty() || id.size() > 255 || value.empty() || (!expected.empty() && !ValidVersion(expected))) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Invalid Nacos POST %s dataId=%s length=%zu bytes=%zu version_size=%zu",
                               context_.c_str(),
                               id.c_str(),
                               id.size(),
                               value.size(),
                               expected.size());
        return EC_BADARGS;
    }
    httplib::Client client(host_, port_);
    Configure(client);
    const httplib::Headers headers{{"casMd5", expected.empty() ? std::string(32, '0') : expected}};
    const httplib::Params params{
        {"group", group_}, {"namespaceId", namespace_id_}, {"dataId", id}, {"content", value}, {"type", "text"}};
    // Never fall back to v1 POST: some servers accept the header but overwrite unconditionally.
    auto result = client.Post("/nacos/v2/cs/config", headers, params);
    if (!result) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Nacos POST failed %s dataId=%s transport=%s",
                               context_.c_str(),
                               id.c_str(),
                               httplib::to_string(result.error()).c_str());
        return EC_IO_ERROR;
    }
    rapidjson::Document doc;
    doc.Parse(result->body.data(), result->body.size());
    int code = -1;
    if (doc.IsObject() && doc.HasMember("code") && doc["code"].IsInt()) {
        code = doc["code"].GetInt();
        if (result->status == 200 && code == 0 && doc.HasMember("data") && doc["data"].IsTrue()) {
            return EC_OK;
        }
        if (code == 20005) {
            return EC_MISMATCH;
        }
    }
    // A simultaneous first insert can fail the unique constraint. Confirm
    // the winner by reading it; never treat a transport failure as success.
    if (expected.empty() && result->status == 500) {
        Record existing;
        if (Read(key, existing) == EC_OK) {
            return EC_MISMATCH;
        }
    }
    KVCM_INTERVAL_LOG_WARN(30,
                           "Nacos POST rejected %s dataId=%s http=%d code=%d parse_error=%d",
                           context_.c_str(),
                           id.c_str(),
                           result->status,
                           code,
                           doc.GetParseError());
    return EC_IO_ERROR;
}

} // namespace kv_cache_manager
