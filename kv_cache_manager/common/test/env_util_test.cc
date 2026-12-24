#include "kv_cache_manager/common/env_util.h"
#include "kv_cache_manager/common/unittest.h"

namespace kv_cache_manager {

class EnvUtilTest : public TESTBASE {
public:
    void SetUp() override {}

    void TearDown() override {}
};

TEST_F(EnvUtilTest, TestSimple) {
    ScopedEnv env1("TEST_ENV_VAR", "1");
    ASSERT_EQ(1, EnvUtil::GetEnv("TEST_ENV_VAR", -1));
}

TEST_F(EnvUtilTest, TestCustomEnvLookupHook) {
    ScopedEnv env1("TEST_HOOK_ENV_VAR", "orig");
    ScopedEnv env2("TEST_HOOK_FALLBACK_VAR", "fallback_val");
    ScopedEnv env3("TEST_HOOK_EMPTY_OVERRIDE_VAR", "non_empty");
    ASSERT_EQ("orig", EnvUtil::GetEnv("TEST_HOOK_ENV_VAR", std::string("default")));

    // Alias-only callback: returns nullptr for unknown keys so GetEnvRaw falls
    // back to std::getenv, while preserving non-null empty string overrides.
    auto custom_lookup = [](const char *key) -> const char * {
        if (key == nullptr) {
            return nullptr;
        }
        if (std::string(key) == "TEST_HOOK_ENV_VAR") {
            return "hooked";
        }
        if (std::string(key) == "TEST_HOOK_EMPTY_OVERRIDE_VAR") {
            return "";
        }
        return nullptr;
    };
    EnvUtil::SetEnvLookup(custom_lookup);
    EXPECT_STREQ("hooked", EnvUtil::GetEnvRaw("TEST_HOOK_ENV_VAR"));
    EXPECT_EQ("hooked", EnvUtil::GetEnv("TEST_HOOK_ENV_VAR", std::string("default")));
    EXPECT_STREQ("", EnvUtil::GetEnvRaw("TEST_HOOK_EMPTY_OVERRIDE_VAR"));
    EXPECT_EQ("", EnvUtil::GetEnv("TEST_HOOK_EMPTY_OVERRIDE_VAR", std::string("default")));
    EXPECT_STREQ("fallback_val", EnvUtil::GetEnvRaw("TEST_HOOK_FALLBACK_VAR"));
    EXPECT_EQ("fallback_val", EnvUtil::GetEnv("TEST_HOOK_FALLBACK_VAR", std::string("default")));

    EnvUtil::SetEnvLookup(nullptr);
    EXPECT_STREQ("orig", EnvUtil::GetEnvRaw("TEST_HOOK_ENV_VAR"));
    EXPECT_EQ("orig", EnvUtil::GetEnv("TEST_HOOK_ENV_VAR", std::string("default")));
    EXPECT_STREQ("non_empty", EnvUtil::GetEnvRaw("TEST_HOOK_EMPTY_OVERRIDE_VAR"));
}
} // namespace kv_cache_manager
