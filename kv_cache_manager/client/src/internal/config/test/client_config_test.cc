#include <fstream>
#include <gtest/gtest.h>

#include "kv_cache_manager/client/src/internal/config/client_config.h"
#include "kv_cache_manager/client/src/internal/config/sdk_config.h"
#include "kv_cache_manager/client/src/internal/config/test/config_test_base.h"
#include "kv_cache_manager/common/logger.h"

using namespace kv_cache_manager;

class ClientConfigTest : public ConfigTestBase {};

TEST_F(ClientConfigTest, TestClientConfigSuccess) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_success.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_TRUE(client_config.FromJsonString(file_content));
    ASSERT_EQ(QueryType::QT_UNSPECIFIED, client_config.default_query_type());
    const auto &channel = client_config.meta_channel_config();
    EXPECT_EQ(0u, channel.match_connection_num());
    EXPECT_EQ(1u, channel.default_connection_num());
    EXPECT_EQ(0u, channel.match_call_timeout());
    EXPECT_EQ(100u, channel.effective_match_call_timeout());
}

TEST_F(ClientConfigTest, TestMetaChannelConfig) {
    MetaChannelConfig channel, restored;
    auto check = [&](const char *json, uint32_t match, uint32_t defaults, uint32_t match_ms, uint32_t default_ms) {
        SCOPED_TRACE(json);
        ASSERT_TRUE(channel.FromJsonString(json));
        EXPECT_EQ(match, channel.effective_match_connection_num());
        EXPECT_EQ(defaults, channel.effective_default_connection_num());
        EXPECT_EQ(match_ms, channel.effective_match_call_timeout());
        EXPECT_EQ(default_ms, channel.effective_default_call_timeout());
    };
    check(R"({"match_connection_num":0,"default_connection_num":0,"match_call_timeout":0,"call_timeout":0})",
          0, 1, 100, 100);
    ASSERT_TRUE(restored.FromJsonString(channel.ToJsonString()));
    EXPECT_EQ(0u, restored.match_connection_num());
    EXPECT_EQ(0u, restored.default_connection_num());
    EXPECT_EQ(0u, restored.match_call_timeout());
    EXPECT_EQ(0u, restored.call_timeout());
    EXPECT_EQ(channel, restored);
    check(R"({"match_connection_num":0,"default_connection_num":3,"match_call_timeout":50,"call_timeout":300})",
          0, 3, 50, 300);
    check(R"({"match_connection_num":2,"call_timeout":300})", 2, 1, 300, 300);
    check(R"({"match_connection_num":32,"default_connection_num":32,"match_call_timeout":3600000})",
          32, 32, 3600000, 300);
    check("{}", 0, 1, 300, 300);

    const ClientConfig original{};
    for (const std::string field : {"retry_time", "connection_timeout", "call_timeout",
                                    "match_connection_num", "default_connection_num", "match_call_timeout"}) {
        auto other = original;
        ASSERT_TRUE(other.meta_channel_config_.FromJsonString("{\"" + field + "\":2}"));
        EXPECT_NE(original, other) << field;
    }
}

TEST_F(ClientConfigTest, TestInvalidMetaChannelConfig) {
    for (const std::string field : {"match_connection_num", "default_connection_num", "match_call_timeout"}) {
        const auto overflow = field == "match_call_timeout" ? "3600001" : "33";
        for (const auto *value : {overflow, "-1", "4294967297", "1.5", "true", R"("1")"}) {
            const auto json = "{\"" + field + "\":" + value + "}";
            EXPECT_FALSE(MetaChannelConfig().FromJsonString(json)) << json;
        }
    }
}

TEST_F(ClientConfigTest, TestClientConfigDefaultQueryType) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_success.json");
    ASSERT_FALSE(file_content.empty());
    const std::string location_spec_infos_field = R"(    "location_spec_infos": {)";
    const auto pos = file_content.find(location_spec_infos_field);
    ASSERT_NE(std::string::npos, pos);
    file_content.insert(pos, R"(    "default_query_type": 4,
)");
    ASSERT_TRUE(client_config.FromJsonString(file_content));
    ASSERT_EQ(QueryType::QT_PREFIX_MATCH_WITH_MAMBA, client_config.default_query_type());
    ASSERT_NE(std::string::npos, client_config.ToJsonString().find("\"default_query_type\":4"));
}

TEST_F(ClientConfigTest, TestClientConfigSwaDefaultQueryType) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_success.json");
    ASSERT_FALSE(file_content.empty());
    const std::string location_spec_infos_field = R"(    "location_spec_infos": {)";
    const auto pos = file_content.find(location_spec_infos_field);
    ASSERT_NE(std::string::npos, pos);
    file_content.insert(pos, R"(    "default_query_type": 5,
)");
    ASSERT_TRUE(client_config.FromJsonString(file_content));
    ASSERT_EQ(QueryType::QT_PREFIX_MATCH_WITH_SWA, client_config.default_query_type());
    ASSERT_NE(std::string::npos, client_config.ToJsonString().find("\"default_query_type\":5"));
}

TEST_F(ClientConfigTest, TestClientConfigLegacyQueryTypeIsIgnored) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_success.json");
    ASSERT_FALSE(file_content.empty());
    const std::string location_spec_infos_field = R"(    "location_spec_infos": {)";
    const auto pos = file_content.find(location_spec_infos_field);
    ASSERT_NE(std::string::npos, pos);
    file_content.insert(pos, R"(    "query_type": 4,
)");
    ASSERT_TRUE(client_config.FromJsonString(file_content));
    ASSERT_EQ(QueryType::QT_UNSPECIFIED, client_config.default_query_type());
    ASSERT_EQ(std::string::npos, client_config.ToJsonString().find("\"query_type\""));
}

TEST_F(ClientConfigTest, TestClientConfigTairMemPoolSuccess) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_tair_mempool_success.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_TRUE(client_config.FromJsonString(file_content));
    auto sdk_wrapper_config = client_config.sdk_wrapper_config();
    ASSERT_TRUE(sdk_wrapper_config);
    auto sdk_backend_configs_map = sdk_wrapper_config->sdk_backend_configs_map();
    ASSERT_EQ(5, sdk_backend_configs_map.size());
    auto tair_mempool_config = sdk_backend_configs_map[DataStorageType::DATA_STORAGE_TYPE_TAIR_MEMPOOL];
    ASSERT_TRUE(tair_mempool_config);
    ASSERT_EQ("logs/pace_client.log", tair_mempool_config->sdk_log_file_path());
    ASSERT_EQ("DEBUG", tair_mempool_config->sdk_log_level());
    // 需要在sdk wrapper的init阶段填充
    ASSERT_TRUE(tair_mempool_config->spec_byte_sizes_per_block().empty());

    // 再次序列化
    std::string json_string2 = client_config.ToJsonString();
    ASSERT_TRUE(json_string2.find("sdk_log_file_path") != std::string::npos);
    ClientConfig client_config2;
    ASSERT_TRUE(client_config2.FromJsonString(json_string2));
    ASSERT_EQ(client_config, client_config2);
    ASSERT_EQ(json_string2, client_config2.ToJsonString());
}

TEST_F(ClientConfigTest, TestClientConfigEmptyInstanceGroup) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_empty_instance_group.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_FALSE(client_config.FromJsonString(file_content));
}

TEST_F(ClientConfigTest, TestClientConfigEmptyInstanceId) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_empty_instance_id.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_FALSE(client_config.FromJsonString(file_content));
}

TEST_F(ClientConfigTest, TestClientConfigEmptyLocationSpecInfos) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_location_spec_infos_empty.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_FALSE(client_config.FromJsonString(file_content));
}

TEST_F(ClientConfigTest, TestClientConfigInvalidLocationSpecInfo) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_invalid_location_spec_info.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_FALSE(client_config.FromJsonString(file_content));
}

TEST_F(ClientConfigTest, TestClientConfigZeroLocationSpecInfo) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_zero_location_spec_info.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_FALSE(client_config.FromJsonString(file_content));
}

TEST_F(ClientConfigTest, TestClientConfigEquality) {
    // Test with two identical configs loaded from the same file
    ClientConfig client_config1;
    std::string file_content = getFileContent("client_config_success.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_TRUE(client_config1.FromJsonString(file_content));

    ClientConfig client_config2;
    ASSERT_TRUE(client_config2.FromJsonString(file_content));

    // They should be equal
    ASSERT_TRUE(client_config1 == client_config2);
    ASSERT_FALSE(client_config1 != client_config2);

    // Test with different configs
    ClientConfig client_config3;
    std::string file_content2 = getFileContent("client_config_tair_mempool_success.json");
    ASSERT_FALSE(file_content2.empty());
    ASSERT_TRUE(client_config3.FromJsonString(file_content2));

    // They should not be equal
    ASSERT_FALSE(client_config1 == client_config3);
    ASSERT_TRUE(client_config1 != client_config3);
}

TEST_F(ClientConfigTest, TestClientConfigSelfEquality) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_success.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_TRUE(client_config.FromJsonString(file_content));

    // A config should be equal to itself
    ASSERT_TRUE(client_config == client_config);
    ASSERT_FALSE(client_config != client_config);
}

TEST_F(ClientConfigTest, TestClientConfigInvalidLocationSpecGroup) {
    ClientConfig client_config;
    std::string file_content = getFileContent("client_config_success_invalid_location_spec_groups.json");
    ASSERT_FALSE(file_content.empty());
    ASSERT_FALSE(client_config.FromJsonString(file_content));
}
