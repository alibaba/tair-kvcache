#include "src/master/config/registry_redis_backend.h"

#include <cassert>

#include "src/master/common/logger.h"

namespace kv_cache_manager {

RegistryRedisBackend::~RegistryRedisBackend() { client_.reset(); }
ErrorCode RegistryRedisBackend::Init(const StandardUri &standard_uri) noexcept {
    client_ = std::make_unique<RedisClientExt>(standard_uri);
    if (!client_ || !client_->Open()) {
        KVCM_LOG_ERROR("registry redis backend fail to open redis client");
        return EC_ERROR;
    }

    std::string cluster_name = standard_uri.GetParam("cluster_name");
    if (cluster_name.empty()) {
        KVCM_LOG_ERROR("registry redis backend fail to find cluster_name arg from uri");
        return EC_CONFIG_ERROR;
    }
    config_key_prefix_ = "kvcache_registry:" + cluster_name + ":";

    int64_t db_index = 0;
    standard_uri.GetParamAs("db", db_index);
    KVCM_LOG_INFO(
        "registry redis backend init successfully, cluster[%s], redis db[%ld]", cluster_name.c_str(), db_index);
    return EC_OK;
}

ErrorCode RegistryRedisBackend::Load(const std::string &key, std::map<std::string, std::string> &out_value) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    std::vector<std::map<std::string, std::string>> out_fields;
    auto error_codes = client_->GetAllFields({config_key_prefix_ + key}, out_fields);
    assert(error_codes.size() == 1 && out_fields.size() == 1);
    out_value = std::move(out_fields[0]);
    return error_codes[0];
}

ErrorCode RegistryRedisBackend::Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    auto error_codes = client_->RedisClient::Set({config_key_prefix_ + key}, {value});
    assert(error_codes.size() == 1);
    return error_codes[0];
}

ErrorCode RegistryRedisBackend::Delete(const std::string &key) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    auto error_codes = client_->Delete({config_key_prefix_ + key});
    assert(error_codes.size() == 1);
    return error_codes[0];
}

ErrorCode
RegistryRedisBackend::UpsertField(const std::string &key, const std::string &field, const std::string &value) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    return client_->Upsert({config_key_prefix_ + key}, {{{field, value}}})[0];
}

ErrorCode RegistryRedisBackend::DeleteField(const std::string &key, const std::string &field) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    return client_->DeleteFields({config_key_prefix_ + key}, {{field}})[0];
}

ErrorCode RegistryRedisBackend::CompareInstanceField(const std::string &key,
                                                     const std::string &id,
                                                     const std::string &expected,
                                                     const std::string &desired) {
    static const std::string script = R"(
        local current = redis.call('HGET', KEYS[1], ARGV[1]) or ''
        if current == ARGV[3] then return 'ok' end
        if current == '' and ARGV[2] ~= '' then return 'missing' end
        if current ~= ARGV[2] then return 'stale' end
        if ARGV[3] == '' then redis.call('HDEL', KEYS[1], ARGV[1])
        else redis.call('HSET', KEYS[1], ARGV[1], ARGV[3]) end
        return 'ok'
    )";
    std::lock_guard lock(client_mutex_);
    std::string result;
    const auto ec = client_->Eval(script, {config_key_prefix_ + key}, {id, expected, desired}, result);
    if (ec != EC_OK || result == "ok") {
        return ec;
    }
    return result == "missing" ? EC_NOENT : EC_MISMATCH;
}

} // namespace kv_cache_manager
