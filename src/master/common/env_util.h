#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

namespace kv_cache_manager {

class EnvUtil {
public:
    using EnvLookupFn = const char *(*)(const char *);

    // Registers an optional process-wide environment lookup hook (e.g., for
    // alias resolution). When the hook returns non-null (including an empty
    // string), that value is returned directly; returning nullptr falls back to
    // std::getenv. Passing nullptr restores direct std::getenv lookup.
    static void SetEnvLookup(EnvLookupFn fn);
    static const char *GetEnvRaw(const char *key);
    template <typename T>
    static T GetEnv(const std::string &key, const T &defaultValue);
    static std::string GetEnv(const std::string &key, const std::string &defaultValue);
};

struct ScopedEnv {
    ScopedEnv(const char *name, const char *value) : name_(name) {
        const char *previous = std::getenv(name_);
        if (previous) {
            has_previous_ = true;
            previous_ = previous;
        }
        if (value) {
            setenv(name_, value, 1);
        } else {
            unsetenv(name_);
        }
    }
    ~ScopedEnv() {
        if (has_previous_) {
            setenv(name_, previous_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    ScopedEnv(const ScopedEnv &) = delete;
    ScopedEnv &operator=(const ScopedEnv &) = delete;
    const char *name_;
    bool has_previous_ = false;
    std::string previous_;
};

extern template int32_t EnvUtil::GetEnv<int32_t>(const std::string &, const int32_t &);
extern template int64_t EnvUtil::GetEnv<int64_t>(const std::string &, const int64_t &);
extern template bool EnvUtil::GetEnv<bool>(const std::string &, const bool &);

} // namespace kv_cache_manager
