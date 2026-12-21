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
    startup_key_ = "kvcm_bootstrap:" + cluster_name;

    int64_t db_index = 0;
    standard_uri.GetParamAs("db", db_index);
    KVCM_LOG_INFO(
        "registry redis backend init successfully, cluster[%s], redis db[%ld]", cluster_name.c_str(), db_index);
    return EC_OK;
}

ErrorCode RegistryRedisBackend::Load(const std::string &key, std::map<std::string, std::string> &out_value) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    std::vector<std::map<std::string, std::string>> out_fields;
    auto error_codes = client_->GetAllFields({key.empty() ? startup_key_ : config_key_prefix_ + key}, out_fields);
    assert(error_codes.size() == 1 && out_fields.size() == 1);
    out_value = std::move(out_fields[0]);
    if (key.empty()) {
        pending_ = out_value.count("pending") ? out_value.at("pending") : "";
    }
    return error_codes[0];
}

ErrorCode RegistryRedisBackend::Save(const std::string &key, const std::map<std::string, std::string> &value) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    if (key.empty()) {
        // Only the first seed wins. Adoption of a legacy registry also
        // requires an absent marker. A lost reply forces a fresh snapshot.
        static const std::string script = R"lua(
            if ARGV[1] == '' then
                if redis.call('EXISTS', KEYS[1]) ~= 0 then return 0 end
            elseif redis.call('HGET', KEYS[1], 'pending') ~= ARGV[1] then
                return 0
            end
            redis.call('HSET', KEYS[1], ARGV[2], ARGV[3])
            if ARGV[2] == 'complete' then redis.call('HDEL', KEYS[1], 'pending') end
            return 1
        )lua";
        if (value.size() != 1) {
            return EC_BADARGS;
        }
        const auto &[state, data] = *value.begin();
        if (state == "pending" && !pending_.empty()) {
            return EC_MISMATCH;
        }
        std::string result;
        auto ec = client_->Eval(script, {startup_key_}, {pending_, state, data}, result);
        if (ec != EC_OK) {
            KVCM_INTERVAL_LOG_WARN(
                30, "Redis startup write failed key=[%s] state=%s ec=%d", startup_key_.c_str(), state.c_str(), ec);
            return ec;
        }
        if (result != "1") {
            return EC_MISMATCH;
        }
        pending_ = state == "pending" ? data : "";
        return EC_OK;
    }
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
    const auto hash = config_key_prefix_ + key;
    if (!pending_.empty() && (key == "storage" || key == "instance_group")) {
        // Keep the one-shot receipt even after an Admin deletion. A delayed
        // seed write must never recreate the field. Both keys share a slot.
        static const std::string script = R"lua(
            if redis.call('EXISTS', KEYS[2]) ~= 0 or redis.call('HLEN', KEYS[1]) ~= 0 then return 0 end
            redis.call('HSET', KEYS[1], ARGV[1], ARGV[2])
            redis.call('SET', KEYS[2], '1')
            return 1
        )lua";
        const auto receipt = "kvcm_seed:{" + RedisClientExt::SlotTag(hash) + "}:" + hash;
        std::string result;
        auto ec = client_->Eval(script, {hash, receipt}, {field, value}, result);
        if (ec != EC_OK) {
            KVCM_INTERVAL_LOG_WARN(
                30, "Redis seed write failed key=[%s] field=[%s] ec=%d", hash.c_str(), field.c_str(), ec);
            return ec;
        }
        return result == "1" ? EC_OK : EC_MISMATCH;
    }
    return client_->Upsert({hash}, {{{field, value}}})[0];
}

ErrorCode RegistryRedisBackend::DeleteField(const std::string &key, const std::string &field) noexcept {
    std::lock_guard<std::mutex> lock(client_mutex_);
    return client_->DeleteFields({config_key_prefix_ + key}, {{field}})[0];
}

} // namespace kv_cache_manager
