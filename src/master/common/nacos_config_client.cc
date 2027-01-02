#include "src/master/common/nacos_config_client.h"

#include <httplib.h>
#include <rapidjson/document.h>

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

} // namespace

bool NacosConfigClient::ValidEndpoint(const StandardUri &uri) {
    return uri.GetProtocol() == "nacos" && !uri.GetHostName().empty() && uri.GetPort() > 0 && uri.GetPort() <= 65535 &&
           uri.GetUserInfo().empty() && !uri.GetParam("group").empty() &&
           (uri.GetPath().empty() || uri.GetPath() == "/");
}

ErrorCode NacosConfigClient::Init(const StandardUri &uri, const std::string &prefix) {
    if (!ValidEndpoint(uri) || prefix.empty()) {
        return EC_BADARGS;
    }
    host_ = uri.GetHostName();
    group_ = uri.GetParam("group");
    namespace_id_ = uri.GetParam("namespace_id");
    if (namespace_id_ == "public") {
        namespace_id_.clear();
    }
    port_ = static_cast<int>(uri.GetPort());
    prefix_ = Encode(prefix) + "-";
    context_ = "uri[" + uri.ToUriString() + "]";
    return mode_ == Mode::ReadOnly ? EC_OK : ProbeCas();
}

std::string NacosConfigClient::DataId(const std::string &key) const { return prefix_ + Encode(key); }

ErrorCode NacosConfigClient::ProbeCas() const {
    // Some gateways silently strip casMd5. Test a deliberately wrong token
    // on a dedicated record before allowing writes.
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
    const auto id = DataId(key);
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
        // A gateway or overloaded Nacos can answer without consulting the lease.
        // Do not classify a missing, forbidden or malformed record as a transient outage.
        const int status = result ? result->status : 0;
        out.temporarily_unavailable = !result || status == 408 || status == 429 || status == 500 || status == 502 ||
                                      status == 503 || status == 504;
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
    const auto modified = doc.FindMember("modifyTime");
    if (modified != doc.MemberEnd() && modified->value.IsInt64() && modified->value.GetInt64() > 0) {
        out.modify_time_ms = modified->value.GetInt64();
    }
    return EC_OK;
}

ErrorCode NacosConfigClient::CompareExchange(const std::string &key,
                                             const std::string &expected,
                                             const std::string &value,
                                             Confirmation confirmation) const {
    if (mode_ == Mode::ReadOnly) {
        return EC_CONFIG_ERROR;
    }
    const auto id = DataId(key);
    if (value.size() > kMaxContentBytes) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Nacos config exceeds capacity %s dataId=%s bytes=%zu limit=%zu",
                               context_.c_str(),
                               id.c_str(),
                               value.size(),
                               kMaxContentBytes);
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
    const int status = result ? result->status : 0;
    rapidjson::Document doc;
    if (result) {
        doc.Parse(result->body.data(), result->body.size());
    }
    int code = -1;
    if (doc.IsObject() && doc.HasMember("code") && doc["code"].IsInt()) {
        code = doc["code"].GetInt();
        if (status == 200 && code == 0 && doc.HasMember("data") && doc["data"].IsTrue()) {
            return EC_OK;
        }
        if (code == 20005) {
            return EC_MISMATCH;
        }
    }
    // A bare 500 on first insert can mean either a duplicate key or a lost
    // acknowledgement. Resolve both with the same read, never a second POST.
    const bool insert_race = expected.empty() && status == 500;
    const bool confirm = confirmation == Confirmation::ExactContent;
    Record existing;
    if ((insert_race || confirm) && Read(key, existing) == EC_OK) {
        if (confirm && existing.content == value) {
            KVCM_INTERVAL_LOG_WARN(30,
                                   "Nacos POST confirmed by readback %s dataId=%s http=%d transport=%s",
                                   context_.c_str(),
                                   id.c_str(),
                                   status,
                                   httplib::to_string(result.error()).c_str());
            return EC_OK;
        }
        if (insert_race) {
            return EC_MISMATCH;
        }
    }
    if (!result) {
        KVCM_INTERVAL_LOG_WARN(30,
                               "Nacos POST failed %s dataId=%s transport=%s",
                               context_.c_str(),
                               id.c_str(),
                               httplib::to_string(result.error()).c_str());
        return EC_IO_ERROR;
    }
    KVCM_INTERVAL_LOG_WARN(30,
                           "Nacos POST rejected %s dataId=%s http=%d code=%d parse_error=%d",
                           context_.c_str(),
                           id.c_str(),
                           status,
                           code,
                           doc.GetParseError());
    return EC_IO_ERROR;
}

} // namespace kv_cache_manager
