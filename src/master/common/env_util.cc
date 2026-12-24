#include "src/master/common/env_util.h"

#include <atomic>

#include "autil/StringUtil.h"

namespace kv_cache_manager {

namespace {
std::atomic<EnvUtil::EnvLookupFn> g_env_lookup{nullptr};
} // namespace

void EnvUtil::SetEnvLookup(EnvLookupFn fn) { g_env_lookup.store(fn, std::memory_order_release); }

EnvUtil::RawLookupResult EnvUtil::LookupRawWithSource(const char *key) {
    if (key == nullptr) {
        return {};
    }
    if (const auto fn = g_env_lookup.load(std::memory_order_acquire)) {
        if (const char *val = fn(key)) {
            return {val, true};
        }
    }
    return {std::getenv(key), false};
}

const char *EnvUtil::GetEnvRaw(const char *key) { return GetEnvRawWithProfile(key, distribution::MasterProfile()); }

const char *EnvUtil::GetEnvRawWithProfile(const char *key, const distribution::Profile &profile) {
    if (key == nullptr) {
        return nullptr;
    }
    if (const auto fn = g_env_lookup.load(std::memory_order_acquire)) {
        if (const char *val = fn(key)) {
            return val;
        }
    }
    const auto candidates = distribution::BuildEnvLookupCandidates(key, profile);
    for (const auto &candidate : candidates) {
        if (const char *val = std::getenv(candidate.c_str())) {
            return val;
        }
    }
    return nullptr;
}

template <typename T>
T EnvUtil::GetEnv(const std::string &key, const T &defaultValue) {
    return GetEnvWithProfile(key, defaultValue, distribution::MasterProfile());
}

std::string EnvUtil::GetEnv(const std::string &key, const std::string &defaultValue) {
    return GetEnvWithProfile(key, defaultValue, distribution::MasterProfile());
}

template <typename T>
T EnvUtil::GetEnvWithProfile(const std::string &key, const T &defaultValue, const distribution::Profile &profile) {
    const char *str = GetEnvRawWithProfile(key.c_str(), profile);
    if (!str) {
        return defaultValue;
    }
    T ret = T();
    auto success = autil::StringUtil::fromString(str, ret);
    return success ? ret : defaultValue;
}

std::string EnvUtil::GetEnvWithProfile(const std::string &key,
                                       const std::string &defaultValue,
                                       const distribution::Profile &profile) {
    const char *str = GetEnvRawWithProfile(key.c_str(), profile);
    return str != nullptr ? str : defaultValue;
}

template int32_t EnvUtil::GetEnv<int32_t>(const std::string &, const int32_t &);
template int64_t EnvUtil::GetEnv<int64_t>(const std::string &, const int64_t &);
template bool EnvUtil::GetEnv<bool>(const std::string &, const bool &);
template int32_t
EnvUtil::GetEnvWithProfile<int32_t>(const std::string &, const int32_t &, const distribution::Profile &);
template int64_t
EnvUtil::GetEnvWithProfile<int64_t>(const std::string &, const int64_t &, const distribution::Profile &);
template bool EnvUtil::GetEnvWithProfile<bool>(const std::string &, const bool &, const distribution::Profile &);

} // namespace kv_cache_manager
