#include "src/master/common/env_util.h"
#include "src/master/common/unittest.h"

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
    ASSERT_EQ("orig", EnvUtil::GetEnv("TEST_HOOK_ENV_VAR", std::string("default")));

    auto custom_lookup = [](const char *key) -> const char * {
        if (key != nullptr && std::string(key) == "TEST_HOOK_ENV_VAR") {
            return "hooked";
        }
        return std::getenv(key);
    };
    EnvUtil::SetEnvLookup(custom_lookup);
    EXPECT_STREQ("hooked", EnvUtil::GetEnvRaw("TEST_HOOK_ENV_VAR"));
    EXPECT_EQ("hooked", EnvUtil::GetEnv("TEST_HOOK_ENV_VAR", std::string("default")));

    EnvUtil::SetEnvLookup(nullptr);
    EXPECT_STREQ("orig", EnvUtil::GetEnvRaw("TEST_HOOK_ENV_VAR"));
    EXPECT_EQ("orig", EnvUtil::GetEnv("TEST_HOOK_ENV_VAR", std::string("default")));
}
} // namespace kv_cache_manager
