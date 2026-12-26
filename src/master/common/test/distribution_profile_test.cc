#include <array>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "src/master/common/distribution_profile.h"
#include "src/master/common/env_util.h"
#include "src/master/common/unittest.h"

using namespace kv_cache_manager;

class DistributionProfileTest : public TESTBASE {
public:
    void SetUp() override { EnvUtil::SetEnvLookup(nullptr); }
    void TearDown() override { EnvUtil::SetEnvLookup(nullptr); }
};

TEST_F(DistributionProfileTest, GeneratedProfilesMatchConstants) {
    const auto &common = distribution::CommonProfile();
    EXPECT_EQ(common.product_name, distribution::kProductName);
    EXPECT_EQ(common.short_name, distribution::kShortName);
    EXPECT_EQ(common.display_config_prefix, distribution::kConfigPrefix);
    EXPECT_EQ(common.env_prefix, distribution::kEnvPrefix);
    EXPECT_EQ(common.default_metrics_prefix, distribution::kDefaultMetricsPrefix);
    EXPECT_EQ(common.config_prefix_count, distribution::kCommonConfigPrefixCount);
    EXPECT_EQ(1u, common.config_prefix_count);
    EXPECT_EQ(common.use_default_banner, distribution::kUseDefaultBanner);
    EXPECT_EQ(common.banner, distribution::kBanner);

    const auto &master = distribution::MasterProfile();
    EXPECT_EQ(master.product_name, distribution::kProductName);
    EXPECT_EQ(master.short_name, distribution::kShortName);
    EXPECT_EQ(master.display_config_prefix, distribution::master::kDisplayConfigPrefix);
    EXPECT_EQ(master.env_prefix, distribution::master::kEnvPrefix);
    EXPECT_EQ(master.default_metrics_prefix, distribution::master::kDefaultMetricsPrefix);
    EXPECT_EQ(master.config_prefix_count, distribution::master::kConfigPrefixCount);
    EXPECT_GT(master.config_prefix_count, 0u);
    EXPECT_EQ(master.use_default_banner, distribution::master::kUseDefaultBanner);
    EXPECT_EQ(master.banner, distribution::master::kBanner);

    const auto &server = distribution::ServerProfile();
    EXPECT_EQ(server.display_config_prefix, distribution::server::kDisplayConfigPrefix);
    EXPECT_EQ(server.env_prefix, distribution::server::kEnvPrefix);
    EXPECT_EQ(server.default_metrics_prefix, distribution::server::kDefaultMetricsPrefix);
    EXPECT_EQ(server.config_prefix_count, distribution::server::kConfigPrefixCount);
    EXPECT_GT(server.config_prefix_count, 0u);

    const auto &client = distribution::ClientProfile();
    EXPECT_EQ(client.display_config_prefix, distribution::client::kDisplayConfigPrefix);
    EXPECT_EQ(client.env_prefix, distribution::client::kEnvPrefix);
    EXPECT_EQ(client.default_metrics_prefix, distribution::client::kDefaultMetricsPrefix);
    EXPECT_EQ(client.config_prefix_count, distribution::client::kConfigPrefixCount);
    EXPECT_GT(client.config_prefix_count, 0u);

    EXPECT_LE(std::strlen(distribution::kThreadNameMetaCq), 15u);
    EXPECT_LE(std::strlen(distribution::kThreadNameParallel), 15u);
    EXPECT_LE(std::strlen(distribution::kThreadNameConsumer), 15u);
    EXPECT_NE(std::string_view(distribution::kThreadNameReplicationSnapshot).find("_replication_snapshot"),
              std::string_view::npos);
}

TEST_F(DistributionProfileTest, StripConfigPrefixRespectsDeclaredPrefixesOnly) {
    static constexpr std::array<std::string_view, 1> kSinglePrefix = {"acme.master"};
    const distribution::Profile single = {
        "ACME",
        "acme",
        "acme.master",
        "ACME_MASTER",
        "acme_master",
        kSinglePrefix.data(),
        kSinglePrefix.size(),
        false,
        "",
    };

    const auto s1 = distribution::StripConfigPrefix("acme.master.service.rpc_port", single);
    EXPECT_TRUE(s1.matched);
    EXPECT_EQ("service.rpc_port", s1.key);
    EXPECT_EQ(0u, s1.precedence);

    // Unlisted kvcm.* prefix must NOT match when only acme.master is configured.
    const auto s2 = distribution::StripConfigPrefix("kvcm.service.rpc_port", single);
    EXPECT_FALSE(s2.matched);
    EXPECT_EQ("kvcm.service.rpc_port", s2.key);

    // Bare relative keys and malformed boundaries must NOT match.
    EXPECT_FALSE(distribution::StripConfigPrefix("service.rpc_port", single).matched);
    EXPECT_FALSE(distribution::StripConfigPrefix("acme_other.service.rpc_port", single).matched);
    EXPECT_FALSE(distribution::StripConfigPrefix("acme.master.", single).matched);
    EXPECT_FALSE(distribution::StripConfigPrefix("acme.master..rpc_port", single).matched);
    EXPECT_FALSE(distribution::StripConfigPrefix("acme.master.rpc_port.", single).matched);

    // Multiple explicitly configured prefixes match in declared priority order.
    static constexpr std::array<std::string_view, 2> kMultiPrefixes = {"acme.master", "kvcm"};
    const distribution::Profile multi = {
        "ACME",
        "acme",
        "acme.master",
        "ACME_MASTER",
        "acme_master",
        kMultiPrefixes.data(),
        kMultiPrefixes.size(),
        false,
        "",
    };
    const auto m1 = distribution::StripConfigPrefix("acme.master.service.rpc_port", multi);
    EXPECT_TRUE(m1.matched);
    EXPECT_EQ("service.rpc_port", m1.key);
    EXPECT_EQ(0u, m1.precedence);

    const auto m2 = distribution::StripConfigPrefix("kvcm.service.rpc_port", multi);
    EXPECT_TRUE(m2.matched);
    EXPECT_EQ("service.rpc_port", m2.key);
    EXPECT_EQ(1u, m2.precedence);

    // Overlapping prefixes use longest match while preserving declaration index as precedence.
    static constexpr std::array<std::string_view, 2> kOverlapping = {"acme", "acme.master"};
    const distribution::Profile overlapping = {
        "ACME",
        "acme",
        "acme",
        "ACME",
        "acme",
        kOverlapping.data(),
        kOverlapping.size(),
        false,
        "",
    };
    const auto o1 = distribution::StripConfigPrefix("acme.master.service.rpc_port", overlapping);
    EXPECT_TRUE(o1.matched);
    EXPECT_EQ("service.rpc_port", o1.key);
    EXPECT_EQ(1u, o1.precedence);

    const auto o2 = distribution::StripConfigPrefix("acme.service.rpc_port", overlapping);
    EXPECT_TRUE(o2.matched);
    EXPECT_EQ("service.rpc_port", o2.key);
    EXPECT_EQ(0u, o2.precedence);

    EXPECT_EQ("acme.master.service.grpc_max_threads",
              distribution::FormatDisplayConfigKey("service.grpc_max_threads", single));
}

TEST_F(DistributionProfileTest, BuildEnvCandidatesSupportsEscapedAndFlatFormsWithoutImplicitFallback) {
    static constexpr std::array<std::string_view, 1> kStandalonePrefixes = {"kvcm"};
    const distribution::Profile standalone = {
        "KVCM",
        "kvcm",
        "kvcm",
        "KVCM",
        "kvcm",
        kStandalonePrefixes.data(),
        kStandalonePrefixes.size(),
        true,
        "",
    };
    const std::vector<std::string> expected_default = {
        "kvcm.service.rpc_port",
        "KVCM_SERVICE_RPC__PORT",
        "KVCM_SERVICE_RPC_PORT",
        "kvcm_service_rpc_port",
    };
    EXPECT_EQ(expected_default, distribution::BuildConfigEnvCandidates("service.rpc_port", standalone));
    EXPECT_EQ(std::vector<std::string>{"KVCM_LOG_LEVEL"},
              distribution::BuildEnvLookupCandidates("KVCM_LOG_LEVEL", standalone));

    static constexpr std::array<std::string_view, 1> kCustomPrefixes = {"acme.master"};
    const distribution::Profile custom = {
        "ACME",
        "acme",
        "acme.master",
        "ACME_MASTER",
        "acme_master",
        kCustomPrefixes.data(),
        kCustomPrefixes.size(),
        false,
        "",
    };

    const std::vector<std::string> expected_rpc = {
        "acme.master.service.rpc_port",
        "ACME_MASTER_SERVICE_RPC__PORT",
        "ACME_MASTER_SERVICE_RPC_PORT",
        "acme_master_service_rpc_port",
    };
    EXPECT_EQ(expected_rpc, distribution::BuildConfigEnvCandidates("service.rpc_port", custom));
    EXPECT_EQ(expected_rpc, distribution::BuildEnvLookupCandidates("kvcm.service.rpc_port", custom));

    // Segments without underscores deduplicate ES-escaped and flat uppercase forms.
    const std::vector<std::string> expected_simple = {
        "acme.master.metrics.prefix",
        "ACME_MASTER_METRICS_PREFIX",
        "acme_master_metrics_prefix",
    };
    EXPECT_EQ(expected_simple, distribution::BuildConfigEnvCandidates("metrics.prefix", custom));

    EXPECT_EQ(std::vector<std::string>{"ACME_MASTER_RECOVER_SCAN_COUNT"},
              distribution::BuildEnvLookupCandidates("KVCM_RECOVER_SCAN_COUNT", custom));
    const std::vector<std::string> expected_lower = {
        "ACME_MASTER_SERVICE_RPC_PORT",
        "acme_master_service_rpc_port",
    };
    EXPECT_EQ(expected_lower, distribution::BuildEnvLookupCandidates("kvcm_service_rpc_port", custom));

    // Arbitrary and optimizer keys pass through untouched.
    EXPECT_EQ(std::vector<std::string>{"POD_IP"}, distribution::BuildEnvLookupCandidates("POD_IP", custom));
    EXPECT_EQ(std::vector<std::string>{"kvcm_optimizer.rpc_port"},
              distribution::BuildEnvLookupCandidates("kvcm_optimizer.rpc_port", custom));
    EXPECT_EQ(std::vector<std::string>{"kvcm_optimizer_rpc_port"},
              distribution::BuildEnvLookupCandidates("kvcm_optimizer_rpc_port", custom));
}

TEST_F(DistributionProfileTest, EnvUtilLookupPrecedenceAndStrictPrefixIsolation) {
    static constexpr std::array<std::string_view, 1> kCustomPrefixes = {"acme.master"};
    const distribution::Profile custom = {
        "ACME",
        "acme",
        "acme.master",
        "ACME_MASTER",
        "acme_master",
        kCustomPrefixes.data(),
        kCustomPrefixes.size(),
        false,
        "",
    };

    {
        // Unlisted kvcm.* / KVCM_* env vars are NOT recognized under acme.master-only profile.
        ScopedEnv legacy_dotted("kvcm.service.rpc_port", "6001");
        ScopedEnv legacy_upper("KVCM_LOG_LEVEL", "DEBUG");
        EXPECT_EQ(nullptr, EnvUtil::GetEnvRawWithProfile("kvcm.service.rpc_port", custom));
        EXPECT_EQ(nullptr, EnvUtil::GetEnvRawWithProfile("KVCM_LOG_LEVEL", custom));

        ScopedEnv flat("ACME_MASTER_SERVICE_RPC_PORT", "7001");
        EXPECT_STREQ("7001", EnvUtil::GetEnvRawWithProfile("kvcm.service.rpc_port", custom));

        ScopedEnv escaped("ACME_MASTER_SERVICE_RPC__PORT", "8001");
        EXPECT_STREQ("8001", EnvUtil::GetEnvRawWithProfile("kvcm.service.rpc_port", custom));

        ScopedEnv dotted("acme.master.service.rpc_port", "9001");
        EXPECT_STREQ("9001", EnvUtil::GetEnvRawWithProfile("kvcm.service.rpc_port", custom));

        // Explicit runtime hook still takes highest precedence.
        EnvUtil::SetEnvLookup([](const char *key) -> const char * {
            if (std::string_view(key) == "kvcm.service.rpc_port") {
                return "9999";
            }
            return nullptr;
        });
        EXPECT_STREQ("9999", EnvUtil::GetEnvRawWithProfile("kvcm.service.rpc_port", custom));
        EnvUtil::SetEnvLookup(nullptr);
    }

    // Explicit empty string on a distribution env var is preserved.
    {
        ScopedEnv custom_empty("ACME_MASTER_TEST_EMPTY_CHECK", "");
        const char *val = EnvUtil::GetEnvRawWithProfile("KVCM_TEST_EMPTY_CHECK", custom);
        ASSERT_NE(nullptr, val);
        EXPECT_STREQ("", val);
    }
}
