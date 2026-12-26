#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "google/protobuf/arena.h"
#include "google/protobuf/util/json_util.h"
#include "google/protobuf/util/message_differencer.h"
#include "google/protobuf/wrappers.pb.h"
#include "src/master/common/unittest.h"
#include "src/master/config/cache_config.h"
#include "src/master/protocol/protobuf/admin_service.pb.h"
#include "src/master/protocol/protobuf/meta_service.pb.h"
#include "src/master/service/util/manager_message_proto_util.h"
#include "src/master/service/util/report_event_json_parser.h"
#include "service/util/fast_proto_json_codec.h"
#include "service/util/proto_message_json_util.h"
#include "service/util/test/service_util_test.pb.h"

namespace kv_cache_manager {

TEST(ProtoConvertTest, MemoryPrimaryRoundTrip) {
    for (bool enabled : {false, true}) {
        proto::admin::CacheConfig proto_config;
        auto *storage = proto_config.mutable_meta_indexer_config()->mutable_meta_storage_backend_config();
        storage->set_storage_type("cached");
        storage->set_storage_uri("redis://backup:6379/?persistent_type=async_redis");
        storage->set_memory_primary(enabled);
        storage->mutable_force_deleting_async_enqueue()->set_value(!enabled);
        CacheConfig config;
        ProtoConvert::CacheConfigFromProto(&proto_config, config);
        EXPECT_EQ(enabled, config.meta_indexer_config()->GetMetaStorageBackendConfig()->GetMemoryPrimary());
        EXPECT_EQ(!enabled,
                  config.meta_indexer_config()->GetMetaStorageBackendConfig()->GetForceDeletingAsyncEnqueue());
        proto::admin::CacheConfig round_trip;
        ProtoConvert::CacheConfigToProto(config, &round_trip);
        EXPECT_EQ(enabled, round_trip.meta_indexer_config().meta_storage_backend_config().memory_primary());
        ASSERT_TRUE(round_trip.meta_indexer_config().meta_storage_backend_config().has_force_deleting_async_enqueue());
        EXPECT_EQ(
            !enabled,
            round_trip.meta_indexer_config().meta_storage_backend_config().force_deleting_async_enqueue().value());
        EXPECT_EQ(storage->storage_uri(), round_trip.meta_indexer_config().meta_storage_backend_config().storage_uri());
    }
    proto::admin::CacheConfig legacy;
    CacheConfig config;
    ProtoConvert::CacheConfigFromProto(&legacy, config);
    EXPECT_FALSE(config.meta_indexer_config()->GetMetaStorageBackendConfig()->GetMemoryPrimary());
    EXPECT_TRUE(config.meta_indexer_config()->GetMetaStorageBackendConfig()->GetForceDeletingAsyncEnqueue());
}

TEST(ProtoConvertTest, MigrationCopyLimitDefaultsAndExplicitValues) {
    struct TestCase {
        const char *json;
        int64_t sync_concurrency;
        int64_t async_concurrency;
        int64_t effective_concurrency;
        uint64_t bytes;
        bool valid;
    };
    const TestCase cases[] = {
        {R"({})", 1, 1024, 1, 1099511627776ULL, true},
        {R"({"migration_config":{}})", 1, 1024, 1, 1099511627776ULL, true},
        {R"({"migration_config":{"copy_execution_mode":"MIGRATION_COPY_ASYNC_REQUIRED"}})",
         1, 1024, 1024, 1099511627776ULL, true},
        {R"({"migration_config":{"copy_max_concurrency":6,"async_copy_max_concurrency":17,"copy_max_inflight_bytes":"12884901888"}})",
         6, 17, 6, 12884901888ULL, true},
        {R"({"migration_config":{"copy_execution_mode":"MIGRATION_COPY_ASYNC_REQUIRED","copy_max_concurrency":6,"async_copy_max_concurrency":17}})",
         6, 17, 17, 1099511627776ULL, true},
        // An old async configuration's sync field must not become an async fallback.
        {R"({"migration_config":{"copy_execution_mode":"MIGRATION_COPY_ASYNC_REQUIRED","copy_max_concurrency":64}})",
         64, 1024, 1024, 1099511627776ULL, true},
        {R"({"migration_config":{"copy_execution_mode":"MIGRATION_COPY_ASYNC_REQUIRED","copy_max_inflight_bytes":"0"}})",
         1, 1024, 1024, 0, false},
        {R"({"migration_config":{"copy_max_concurrency":0}})", 0, 1024, 0, 1099511627776ULL, false},
        {R"({"migration_config":{"copy_max_concurrency":-1}})", -1, 1024, -1, 1099511627776ULL, false},
        {R"({"migration_config":{"async_copy_max_concurrency":0}})", 1, 0, 1, 1099511627776ULL, false},
        {R"({"migration_config":{"async_copy_max_concurrency":-1}})", 1, -1, 1, 1099511627776ULL, false},
    };
    for (const auto &test : cases) {
        SCOPED_TRACE(test.json);
        proto::admin::CacheConfig request;
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(test.json, &request));
        CacheConfig config;
        config.set_migration_copy_max_concurrency(2);
        config.set_migration_async_copy_max_concurrency(3);
        config.set_migration_copy_execution_mode(MigrationCopyExecutionMode::ASYNC_REQUIRED);
        config.set_migration_copy_max_inflight_bytes(64);
        ProtoConvert::CacheConfigFromProto(&request, config);
        EXPECT_EQ(test.sync_concurrency, config.migration_copy_max_concurrency());
        EXPECT_EQ(test.async_concurrency, config.migration_async_copy_max_concurrency());
        EXPECT_EQ(test.effective_concurrency, config.effective_migration_copy_max_concurrency());
        EXPECT_EQ(test.bytes, config.migration_copy_max_inflight_bytes());
        std::string invalid_fields;
        EXPECT_EQ(test.valid, config.migration_config().ValidateRequiredFields(invalid_fields)) << invalid_fields;

        proto::admin::CacheConfig round_trip;
        ProtoConvert::CacheConfigToProto(config, &round_trip);
        ASSERT_TRUE(round_trip.migration_config().has_copy_max_concurrency());
        ASSERT_TRUE(round_trip.migration_config().has_async_copy_max_concurrency());
        ASSERT_TRUE(round_trip.migration_config().has_copy_max_inflight_bytes());
        EXPECT_EQ(test.sync_concurrency, round_trip.migration_config().copy_max_concurrency().value());
        EXPECT_EQ(test.async_concurrency, round_trip.migration_config().async_copy_max_concurrency().value());
        EXPECT_EQ(test.bytes, round_trip.migration_config().copy_max_inflight_bytes().value());

        std::string response_json;
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&round_trip, response_json));
        proto::admin::CacheConfig parsed_response;
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(response_json, &parsed_response));
        EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(round_trip, parsed_response));
    }
}

namespace {

bool ProtobufToJson(const google::protobuf::Message &message, std::string *json) {
    google::protobuf::util::JsonPrintOptions options;
    options.always_print_primitive_fields = true;
    options.preserve_proto_field_names = true;
    return google::protobuf::util::MessageToJsonString(message, json, options).ok();
}

bool ProtobufFromJson(std::string_view json, google::protobuf::Message *message) {
    google::protobuf::util::JsonParseOptions options;
    options.ignore_unknown_fields = true;
    const google::protobuf::StringPiece input(json.data(), static_cast<ptrdiff_t>(json.size()));
    return google::protobuf::util::JsonStringToMessage(input, message, options).ok();
}

std::string JsonWithUnknownObjectNesting(int depth) {
    std::string json = R"({"stringValue":"after","unknown":)";
    for (int i = 0; i < depth; ++i) {
        json += R"({"next":)";
    }
    json += "null";
    json.append(depth, '}');
    json += '}';
    return json;
}

std::string JsonWithUnknownArrayNesting(int depth) {
    std::string json = R"({"stringValue":"after","unknown":)";
    json.append(depth, '[');
    json += "null";
    json.append(depth, ']');
    json += '}';
    return json;
}

} // namespace

class ProtoMessageJsonUtilTest : public TESTBASE {
public:
};

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecHandlesCurrentMapAndWrapperTypes) {
    proto::meta::ReportEventRequest event_request;
    auto *event = event_request.add_events();
    event->set_event_type(proto::meta::EVENT_HEARTBEAT);
    (*event->mutable_heartbeat()->mutable_system_status())["state"] = "ready";
    (*event->mutable_heartbeat()->mutable_system_status())["load"] = "7";

    std::string event_json;
    ASSERT_TRUE(FastProtoJsonCodec::TryToJson(event_request, event_json));
    std::string protobuf_event_json;
    ASSERT_TRUE(ProtobufToJson(event_request, &protobuf_event_json));
    EXPECT_EQ(protobuf_event_json, event_json);
    proto::meta::ReportEventRequest parsed_event;
    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(event_json, &parsed_event));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(event_request, parsed_event));

    proto::admin::MigrationMarkMethodConfig wrapper_message;
    wrapper_message.set_enabled(true);
    wrapper_message.mutable_timeout_ms()->set_value(1234567890123LL);
    std::string wrapper_json;
    ASSERT_TRUE(FastProtoJsonCodec::TryToJson(wrapper_message, wrapper_json));
    EXPECT_EQ(R"({"enabled":true,"timeout_ms":"1234567890123"})", wrapper_json);
    proto::admin::MigrationMarkMethodConfig parsed_wrapper;
    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(wrapper_json, &parsed_wrapper));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(wrapper_message, parsed_wrapper));
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecUInt64WrapperPreservesExactNumericAndStringInputs) {
    ASSERT_TRUE(FastProtoJsonCodec::Supports(google::protobuf::UInt64Value::descriptor()));
    ASSERT_TRUE(FastProtoJsonCodec::Supports(proto::admin::MigrationConfig::descriptor()));
    // Protobuf's serializer emits strings; also exercise unquoted integers that
    // would lose precision if the wrapper parser went through a double.
    const uint64_t values[] = {9007199254740993ULL, std::numeric_limits<uint64_t>::max()};
    for (const uint64_t value : values) {
        const std::string quoted_value = "\"" + std::to_string(value) + "\"";
        for (bool quoted : {false, true}) {
            const std::string input = quoted ? quoted_value : std::to_string(value);
            SCOPED_TRACE(input);
            google::protobuf::UInt64Value wrapper;
            google::protobuf::UInt64Value protobuf_wrapper;
            ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(input, &wrapper));
            ASSERT_TRUE(ProtobufFromJson(input, &protobuf_wrapper));
            EXPECT_EQ(value, wrapper.value());
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_wrapper, wrapper));
            std::string wrapper_json;
            ASSERT_TRUE(FastProtoJsonCodec::TryToJson(wrapper, wrapper_json));
            EXPECT_EQ(quoted_value, wrapper_json);

            const std::string config_input = "{\"copy_max_inflight_bytes\":" + input + "}";
            proto::admin::MigrationConfig config;
            proto::admin::MigrationConfig protobuf_config;
            ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(config_input, &config));
            ASSERT_TRUE(ProtobufFromJson(config_input, &protobuf_config));
            ASSERT_TRUE(config.has_copy_max_inflight_bytes());
            EXPECT_EQ(value, config.copy_max_inflight_bytes().value());
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_config, config));
            std::string config_json;
            std::string protobuf_json;
            ASSERT_TRUE(FastProtoJsonCodec::TryToJson(config, config_json));
            ASSERT_TRUE(ProtobufToJson(protobuf_config, &protobuf_json));
            EXPECT_EQ(protobuf_json, config_json);
        }
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecUInt64WrapperPresence) {
    struct TestCase {
        const char *json;
        bool present;
    };
    const TestCase cases[] = {
        {R"({"copy_max_inflight_bytes":0})", true},
        {R"({"copy_max_inflight_bytes":"0"})", true},
        {R"({"copy_max_inflight_bytes":null})", false},
        {R"({})", false},
    };
    ASSERT_TRUE(FastProtoJsonCodec::Supports(proto::admin::MigrationConfig::descriptor()));
    for (const auto &test : cases) {
        SCOPED_TRACE(test.json);
        proto::admin::MigrationConfig config;
        config.mutable_copy_max_inflight_bytes()->set_value(42);
        config.mutable_copy_max_concurrency()->set_value(7);
        proto::admin::MigrationConfig protobuf_config;
        ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(test.json, &config));
        ASSERT_TRUE(ProtobufFromJson(test.json, &protobuf_config));
        EXPECT_EQ(test.present, config.has_copy_max_inflight_bytes());
        EXPECT_EQ(0u, config.copy_max_inflight_bytes().value());
        EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_config, config));
        std::string config_json;
        std::string protobuf_json;
        ASSERT_TRUE(FastProtoJsonCodec::TryToJson(config, config_json));
        ASSERT_TRUE(ProtobufToJson(protobuf_config, &protobuf_json));
        EXPECT_EQ(protobuf_json, config_json);
        EXPECT_EQ(test.present, config_json.find("\"copy_max_inflight_bytes\":\"0\"") != std::string::npos);
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecRejectsInvalidUInt64WrappersTransactionally) {
    // Protobuf 3.8 converts overflowing unquoted integers through double and
    // checks the result only after casting to uint64_t. That cast is undefined
    // for 2^64, so protobuf's rejection is not a portable oracle for this test.
    // Verify the fast codec's strict rejection and transactional behavior directly.
    const char *invalid_values[] = {"-1", "\"-1\"", "18446744073709551616", "\"18446744073709551616\""};
    ASSERT_TRUE(FastProtoJsonCodec::Supports(google::protobuf::UInt64Value::descriptor()));
    ASSERT_TRUE(FastProtoJsonCodec::Supports(proto::admin::MigrationConfig::descriptor()));
    for (const char *value : invalid_values) {
        SCOPED_TRACE(value);
        google::protobuf::UInt64Value wrapper;
        wrapper.set_value(42);
        EXPECT_FALSE(FastProtoJsonCodec::TryFromJson(value, &wrapper));
        EXPECT_EQ(42u, wrapper.value());

        proto::admin::MigrationConfig config;
        config.mutable_copy_max_concurrency()->set_value(7);
        config.mutable_copy_max_inflight_bytes()->set_value(42);
        const std::string before = config.SerializeAsString();
        // Parse a valid sibling first: failure must not commit a partial message.
        const std::string input = std::string("{\"copy_max_concurrency\":9,\"copy_max_inflight_bytes\":") + value + "}";
        EXPECT_FALSE(FastProtoJsonCodec::TryFromJson(input, &config));
        EXPECT_EQ(before, config.SerializeAsString());
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecHandlesBytesWithProtobufBase64Semantics) {
    UnsupportedBytesMessage message;
    message.set_value(std::string("\0\1\2", 3));
    ASSERT_TRUE(FastProtoJsonCodec::Supports(message.GetDescriptor()));

    std::string json;
    ASSERT_TRUE(FastProtoJsonCodec::TryToJson(message, json));
    EXPECT_EQ(R"({"value":"AAEC"})", json);

    UnsupportedBytesMessage parsed;
    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(json, &parsed));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(message, parsed));
}

TEST_F(ProtoMessageJsonUtilTest, TestUnsupportedTypesFallBackToProtobufJsonUtil) {
    UnsupportedMapBytesMessage map_bytes;
    (*map_bytes.mutable_value())["key"] = std::string("\0\1\2", 3);
    EXPECT_FALSE(FastProtoJsonCodec::Supports(map_bytes.GetDescriptor()));
    std::string protobuf_map_json;
    std::string compatible_map_json;
    ASSERT_TRUE(ProtobufToJson(map_bytes, &protobuf_map_json));
    ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&map_bytes, compatible_map_json));
    EXPECT_EQ(protobuf_map_json, compatible_map_json);
    UnsupportedMapBytesMessage parsed_map_bytes;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(compatible_map_json, &parsed_map_bytes));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(map_bytes, parsed_map_bytes));

    UnsupportedNullValueMessage null_value;
    null_value.set_value(google::protobuf::NULL_VALUE);
    EXPECT_FALSE(FastProtoJsonCodec::Supports(null_value.GetDescriptor()));
    std::string protobuf_null_json;
    std::string compatible_null_json;
    ASSERT_TRUE(ProtobufToJson(null_value, &protobuf_null_json));
    ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&null_value, compatible_null_json));
    EXPECT_EQ(protobuf_null_json, compatible_null_json);
    UnsupportedNullValueMessage parsed_null_value;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(compatible_null_json, &parsed_null_value));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(null_value, parsed_null_value));
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecParsesArenaMessageTransactionally) {
    google::protobuf::Arena arena;
    auto *request = google::protobuf::Arena::CreateMessage<proto::meta::GetCacheLocationsByBackendRequest>(&arena);
    request->set_trace_id("before");
    ASSERT_NE(nullptr, request->GetArena());

    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(
        R"({"trace_id":"after","instance_id":"instance","query_type":"QT_BATCH_GET","block_keys":["1","2"]})",
        request));
    EXPECT_EQ("after", request->trace_id());
    EXPECT_EQ(2, request->block_keys_size());

    EXPECT_FALSE(FastProtoJsonCodec::TryFromJson(R"({"block_keys":["invalid"]})", request));
    EXPECT_EQ("after", request->trace_id());
    EXPECT_EQ(2, request->block_keys_size());
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecBoundsDomNestingBeforeTraversingUnknownFields) {
    // The root object counts as one level, matching protobuf 3.8's default
    // maximum of 100 nested JSON objects.
    const std::string supported_depth = JsonWithUnknownObjectNesting(99);
    SimpleMessage protobuf_supported;
    SimpleMessage fast_supported;
    ASSERT_TRUE(ProtobufFromJson(supported_depth, &protobuf_supported));
    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(supported_depth, &fast_supported));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_supported, fast_supported));

    const std::string excessive_object_depth = JsonWithUnknownObjectNesting(100);
    SimpleMessage protobuf_rejected;
    EXPECT_FALSE(ProtobufFromJson(excessive_object_depth, &protobuf_rejected));
    SimpleMessage fast_rejected;
    fast_rejected.set_stringvalue("before");
    EXPECT_FALSE(FastProtoJsonCodec::TryFromJson(excessive_object_depth, &fast_rejected));
    EXPECT_EQ("before", fast_rejected.stringvalue());

    // Protobuf 3.8 does not count arrays in its object recursion limit. The
    // fast DOM parser bounds both container kinds and delegates this uncommon
    // shape to protobuf, preserving the public API behavior without building
    // an arbitrarily deep DOM.
    const std::string excessive_array_depth = JsonWithUnknownArrayNesting(4096);
    SimpleMessage protobuf_array;
    ASSERT_TRUE(ProtobufFromJson(excessive_array_depth, &protobuf_array));
    SimpleMessage fast_array;
    fast_array.set_stringvalue("before");
    EXPECT_FALSE(FastProtoJsonCodec::TryFromJson(excessive_array_depth, &fast_array));
    EXPECT_EQ("before", fast_array.stringvalue());

    SimpleMessage compatible_array;
    compatible_array.set_stringvalue("before");
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(excessive_array_depth, &compatible_array));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_array, compatible_array));
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecPreservesJsonSemanticsWithoutHtmlSafeEscaping) {
    SimpleMessage source;
    source.set_stringvalue("</script><value>");

    std::string protobuf_json;
    std::string fast_json;
    ASSERT_TRUE(ProtobufToJson(source, &protobuf_json));
    ASSERT_TRUE(FastProtoJsonCodec::TryToJson(source, fast_json));
    EXPECT_NE(protobuf_json, fast_json);
    EXPECT_NE(std::string::npos, protobuf_json.find(R"(\u003c/script\u003e)"));
    EXPECT_NE(std::string::npos, fast_json.find("</script>"));

    SimpleMessage protobuf_parsed;
    SimpleMessage fast_parsed;
    ASSERT_TRUE(ProtobufFromJson(protobuf_json, &protobuf_parsed));
    ASSERT_TRUE(ProtobufFromJson(fast_json, &fast_parsed));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(source, protobuf_parsed));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(source, fast_parsed));

    std::string compatible_json;
    ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&source, compatible_json));
    EXPECT_EQ(fast_json, compatible_json);
}

TEST_F(ProtoMessageJsonUtilTest, TestFastCodecMatchesProtobufForScalarEdgeCases) {
    SimpleMessage source;
    source.set_int32value(std::numeric_limits<int32_t>::min());
    source.set_uint32value(std::numeric_limits<uint32_t>::max());
    source.set_int64value(std::numeric_limits<int64_t>::min());
    source.set_uint64value(std::numeric_limits<uint64_t>::max());
    source.set_doublevalue(std::numeric_limits<double>::infinity());
    source.set_floatvalue(-std::numeric_limits<float>::infinity());
    source.set_boolvalue(true);
    constexpr char kSpecialString[] = "quote:\" slash:\\ newline:\n nul:\0 unicode:雪";
    source.set_stringvalue(kSpecialString, sizeof(kSpecialString) - 1);

    std::string protobuf_json;
    std::string fast_json;
    ASSERT_TRUE(ProtobufToJson(source, &protobuf_json));
    ASSERT_TRUE(FastProtoJsonCodec::TryToJson(source, fast_json));
    EXPECT_EQ(protobuf_json, fast_json);

    const std::string compatible_json =
        R"({"int32Value":"-2147483648","uint32Value":"4294967295","int64Value":-9223372036854775808,"uint64Value":"18446744073709551615","doubleValue":"Infinity","floatValue":"-Infinity","boolValue":true,"stringValue":"unicode:\u96ea","future":{"ignored":true}})";
    SimpleMessage protobuf_parsed;
    SimpleMessage fast_parsed;
    ASSERT_TRUE(ProtobufFromJson(compatible_json, &protobuf_parsed));
    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(compatible_json, &fast_parsed));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_parsed, fast_parsed));

    SimpleMessage invalid_utf8;
    invalid_utf8.set_stringvalue(std::string(1, static_cast<char>(0xff)));
    std::string protobuf_invalid_json;
    std::string fast_invalid_json;
    std::string compatible_invalid_json;
    ASSERT_TRUE(ProtobufToJson(invalid_utf8, &protobuf_invalid_json));
    EXPECT_FALSE(FastProtoJsonCodec::TryToJson(invalid_utf8, fast_invalid_json));
    EXPECT_TRUE(fast_invalid_json.empty());
    ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&invalid_utf8, compatible_invalid_json));
    EXPECT_EQ(protobuf_invalid_json, compatible_invalid_json);

    proto::meta::ReportEventRequest invalid_map_utf8;
    auto *heartbeat = invalid_map_utf8.add_events()->mutable_heartbeat();
    (*heartbeat->mutable_system_status())["state"] = std::string(1, static_cast<char>(0xff));
    EXPECT_FALSE(FastProtoJsonCodec::TryToJson(invalid_map_utf8, fast_invalid_json));
}

TEST_F(ProtoMessageJsonUtilTest, TestToJsonSimple) {
    { // Empty msg
        SimpleMessage msg;
        std::string json;
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&msg, json));
        ASSERT_EQ("{\"int32Value\":0,\"uint32Value\":0,\"int64Value\":\"0\",\"uint64Value\":\"0\",\"doubleValue\":0,"
                  "\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"}",
                  json);
    }
    { // full message
        SimpleMessage msg;
        msg.set_int32value(111);
        msg.set_uint32value(222);
        msg.set_int64value(333);
        msg.set_uint64value(444);
        msg.set_doublevalue(555.555);
        msg.set_floatvalue(666.666);
        msg.set_boolvalue(true);
        msg.set_stringvalue("hello");
        std::string json;
        std::string expected(
            "{\"int32Value\":111,\"uint32Value\":222,\"int64Value\":\"333\",\"uint64Value\":\"444\",\"doubleValue\":"
            "555.555,\"floatValue\":666.666,\"boolValue\":true,\"stringValue\":\"hello\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&msg, json));
        ASSERT_EQ(expected, json);
    }
    { // part message
        SimpleMessage msg;
        msg.set_int32value(111);
        msg.set_uint32value(222);
        msg.set_stringvalue("hello");
        std::string json;
        std::string expected("{\"int32Value\":111,\"uint32Value\":222,\"int64Value\":\"0\",\"uint64Value\":\"0\","
                             "\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"hello\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&msg, json));
        ASSERT_EQ(expected, json);
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestToJsonNullPtr) {
    std::string json;
    ASSERT_FALSE(ProtoMessageJsonUtil::ToJson(nullptr, json));
    ASSERT_EQ("", json);
}

TEST_F(ProtoMessageJsonUtilTest, TestToJsonPreservesProtobufAppendBehavior) {
    SimpleMessage message;
    std::string json = "prefix:";
    ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&message, json));
    EXPECT_EQ("prefix:{\"int32Value\":0,\"uint32Value\":0,\"int64Value\":\"0\",\"uint64Value\":\"0\","
              "\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"}",
              json);
}

TEST_F(ProtoMessageJsonUtilTest, TestToJsonEnum) {
    { // normal
        EnumMessage msg;
        msg.set_enumvalue(TEST_ENUM_1);
        std::string json;
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&msg, json));
        ASSERT_EQ("{\"enumValue\":\"TEST_ENUM_1\"}", json);
    }
    { // unspecified
        EnumMessage msg;
        msg.set_enumvalue(TEST_NUM_UNSPECIFIED);
        std::string json;
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&msg, json));
        ASSERT_EQ("{\"enumValue\":\"TEST_NUM_UNSPECIFIED\"}", json);
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestToJsonOneOf) {
    {
        OneOfMeaaage msg;
        msg.set_v1(11);
        std::string json;
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&msg, json));
        ASSERT_EQ("{\"v1\":\"11\"}", json);
    }
    {
        OneOfMeaaage msg;
        msg.set_v2(22);
        std::string json;
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&msg, json));
        ASSERT_EQ("{\"v2\":\"22\"}", json);
    }
    {
        OneOfMeaaage one_of_msg;
        SimpleMessage *simple_msg = new SimpleMessage;
        simple_msg->set_int32value(111);
        simple_msg->set_uint32value(222);
        simple_msg->set_stringvalue("hello");
        one_of_msg.set_allocated_v3(simple_msg);
        std::string json;
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&one_of_msg, json));
        ASSERT_EQ("{\"v3\":{\"int32Value\":111,\"uint32Value\":222,\"int64Value\":\"0\",\"uint64Value\":\"0\","
                  "\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"hello\"}}",
                  json);
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestToJsonRepeated) {
    {
        RepeatMessage repeated_msg;
        std::string json;
        repeated_msg.add_int32vec(1);
        repeated_msg.add_int32vec(2);
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&repeated_msg, json));
        ASSERT_EQ("{\"int32Vec\":[1,2],\"simpleMsgVec\":[],\"enumMsgVec\":[],\"oneOfVec\":[]}", json);
    }
    {
        RepeatMessage repeated_msg;
        std::string json;
        repeated_msg.add_int32vec(1);
        repeated_msg.add_simplemsgvec();
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&repeated_msg, json));
        ASSERT_EQ("{\"int32Vec\":[1],\"simpleMsgVec\":[{\"int32Value\":0,\"uint32Value\":0,\"int64Value\":\"0\","
                  "\"uint64Value\":\"0\",\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"}],"
                  "\"enumMsgVec\":[],\"oneOfVec\":[]}",
                  json);
    }
    {
        RepeatMessage repeated_msg;
        std::string json;
        repeated_msg.add_int32vec(1);
        repeated_msg.add_simplemsgvec();
        repeated_msg.add_simplemsgvec();
        auto simple_value_1 = repeated_msg.mutable_simplemsgvec(0);
        simple_value_1->set_int32value(100);
        auto simple_value_2 = repeated_msg.mutable_simplemsgvec(1);
        simple_value_2->set_doublevalue(111.111);
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&repeated_msg, json));
        ASSERT_EQ("{\"int32Vec\":[1],\"simpleMsgVec\":[{\"int32Value\":100,\"uint32Value\":0,\"int64Value\":\"0\","
                  "\"uint64Value\":\"0\",\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"},"
                  "{\"int32Value\":0,\"uint32Value\":0,\"int64Value\":\"0\",\"uint64Value\":\"0\","
                  "\"doubleValue\":111.111,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"}],"
                  "\"enumMsgVec\":[],\"oneOfVec\":[]}",
                  json);
    }
    {
        RepeatMessage repeated_msg;
        std::string json;
        repeated_msg.add_int32vec(1);
        repeated_msg.add_simplemsgvec();
        repeated_msg.add_simplemsgvec();
        auto simple_value_1 = repeated_msg.mutable_simplemsgvec(0);
        simple_value_1->set_int32value(100);
        repeated_msg.add_enummsgvec();
        repeated_msg.add_enummsgvec();
        auto enum_value_1 = repeated_msg.mutable_enummsgvec(0);
        enum_value_1->set_enumvalue(TEST_ENUM_2);
        auto enum_value_2 = repeated_msg.mutable_enummsgvec(1);
        enum_value_2->set_enumvalue(TEST_ENUM_3);
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&repeated_msg, json));
        ASSERT_EQ("{\"int32Vec\":[1],\"simpleMsgVec\":[{\"int32Value\":100,\"uint32Value\":0,\"int64Value\":\"0\","
                  "\"uint64Value\":\"0\",\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"},"
                  "{\"int32Value\":0,\"uint32Value\":0,\"int64Value\":\"0\",\"uint64Value\":\"0\",\"doubleValue\":0,"
                  "\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"}],"
                  "\"enumMsgVec\":[{\"enumValue\":\"TEST_ENUM_2\"},{\"enumValue\":\"TEST_ENUM_3\"}],\"oneOfVec\":[]}",
                  json);
    }
    {
        RepeatMessage repeated_msg;
        std::string json;
        repeated_msg.add_int32vec(1);
        repeated_msg.add_simplemsgvec();
        repeated_msg.add_simplemsgvec();
        auto simple_value_1 = repeated_msg.mutable_simplemsgvec(0);
        simple_value_1->set_int32value(100);
        repeated_msg.add_enummsgvec();
        repeated_msg.add_enummsgvec();
        auto enum_value_1 = repeated_msg.mutable_enummsgvec(0);
        enum_value_1->set_enumvalue(TEST_ENUM_2);
        auto enum_value_2 = repeated_msg.mutable_enummsgvec(1);
        enum_value_2->set_enumvalue(TEST_NUM_UNSPECIFIED);
        repeated_msg.add_oneofvec();
        repeated_msg.add_oneofvec();
        repeated_msg.add_oneofvec();
        auto oneof_value_1 = repeated_msg.mutable_oneofvec(0);
        oneof_value_1->set_v1(1);
        SimpleMessage *simple_msg = new SimpleMessage;
        simple_msg->set_int32value(111);
        simple_msg->set_uint32value(222);
        simple_msg->set_stringvalue("hello");
        auto oneof_value_2 = repeated_msg.mutable_oneofvec(2);
        oneof_value_2->set_allocated_v3(simple_msg);
        ASSERT_TRUE(ProtoMessageJsonUtil::ToJson(&repeated_msg, json));
        ASSERT_EQ("{\"int32Vec\":[1],\"simpleMsgVec\":[{\"int32Value\":100,\"uint32Value\":0,\"int64Value\":\"0\","
                  "\"uint64Value\":\"0\",\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"},"
                  "{\"int32Value\":0,\"uint32Value\":0,\"int64Value\":\"0\",\"uint64Value\":\"0\",\"doubleValue\":0,"
                  "\"floatValue\":0,\"boolValue\":false,\"stringValue\":\"\"}],"
                  "\"enumMsgVec\":[{\"enumValue\":\"TEST_ENUM_2\"},{\"enumValue\":\"TEST_NUM_UNSPECIFIED\"}],"
                  "\"oneOfVec\":[{\"v1\":\"1\"},{},{\"v3\":{\"int32Value\":111,\"uint32Value\":222,"
                  "\"int64Value\":\"0\",\"uint64Value\":\"0\",\"doubleValue\":0,\"floatValue\":0,\"boolValue\":false,"
                  "\"stringValue\":\"hello\"}}]}",
                  json);
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFromJsonSimple) {
    { // Empty msg
        SimpleMessage msg;
        std::string json = "{}";
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(0, msg.int32value());
        ASSERT_EQ(0, msg.uint32value());
        ASSERT_EQ(0, msg.int64value());
        ASSERT_EQ(0, msg.uint64value());
        ASSERT_EQ(0, msg.doublevalue());
        ASSERT_EQ(0, msg.floatvalue());
        ASSERT_EQ(false, msg.boolvalue());
        ASSERT_EQ(std::string(), msg.stringvalue());
    }
    { // full message
        SimpleMessage msg;
        std::string json(
            "{\"int32Value\":111,\"uint32Value\":222,\"int64Value\":\"333\",\"uint64Value\":\"444\",\"doubleValue\":"
            "555.555,\"floatValue\":666.666,\"boolValue\":true,\"stringValue\":\"hello\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(111, msg.int32value());
        ASSERT_EQ(222, msg.uint32value());
        ASSERT_EQ(333, msg.int64value());
        ASSERT_EQ(444, msg.uint64value());
        ASSERT_EQ(555.555, msg.doublevalue());
        ASSERT_EQ((float)666.666, msg.floatvalue());
        ASSERT_EQ(true, msg.boolvalue());
        ASSERT_EQ(std::string("hello"), msg.stringvalue());
    }
    { // part message
        SimpleMessage msg;
        std::string json("{\"int32Value\":111,\"uint32Value\":222,\"stringValue\":\"hello\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(111, msg.int32value());
        ASSERT_EQ(222, msg.uint32value());
        ASSERT_EQ(0, msg.int64value());
        ASSERT_EQ(0, msg.uint64value());
        ASSERT_EQ(0, msg.doublevalue());
        ASSERT_EQ(0, msg.floatvalue());
        ASSERT_EQ(false, msg.boolvalue());
        ASSERT_EQ(std::string("hello"), msg.stringvalue());
    }
    { // unknowns field
        SimpleMessage msg;
        std::string json("{\"int32Value\":111,\"uint32Value\":222,\"stringValue\":\"hello\","
                         " \"unknown\":\"unknown\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(111, msg.int32value());
        ASSERT_EQ(222, msg.uint32value());
        ASSERT_EQ(false, msg.boolvalue());
        ASSERT_EQ(std::string("hello"), msg.stringvalue());
    }
    { // null
        SimpleMessage msg;
        std::string json = "{\"int32Value\":null}";
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(0, msg.int32value());
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFromJsonError) {
    {
        SimpleMessage msg;
        msg.set_int32value(123);
        std::string json = "{\"int32Value\":111,";
        ASSERT_FALSE(ProtoMessageJsonUtil::FromJson(json, &msg));
        EXPECT_EQ(123, msg.int32value());
    }
    {
        SimpleMessage msg;
        msg.set_int32value(123);
        std::string json = "{\"int32Value\":\"not_int\"}";
        ASSERT_FALSE(ProtoMessageJsonUtil::FromJson(json, &msg));
        EXPECT_EQ(123, msg.int32value());
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFromJsonHonorsNonNullTerminatedViewBounds) {
    const std::string json = R"({"int32Value":123,"stringValue":"bounded"})";
    const std::string prefix = "ignored-prefix";
    const std::string backing = prefix + json + "!invalid-trailing-bytes";
    const std::string_view bounded(backing.data() + prefix.size(), json.size());

    SimpleMessage msg;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(bounded, &msg));
    EXPECT_EQ(123, msg.int32value());
    EXPECT_EQ("bounded", msg.stringvalue());

    EXPECT_FALSE(ProtoMessageJsonUtil::FromJson(std::string_view(), &msg));
    EXPECT_FALSE(ProtoMessageJsonUtil::FromJson(bounded, nullptr));
}

TEST_F(ProtoMessageJsonUtilTest, TestReportEventFastJsonParserMatchesGenericParser) {
    const std::string json = R"json({
        "trace_id":"trace-fast",
        "instanceId":"instance-fast",
        "host_ip_port":"10.0.0.8:8080",
        "clientId":"00000000-0000-4000-8000-000000000001",
        "events":[
            {"eventType":"EVENT_NODE_REGISTER","nodeRegister":{"mediums":["mem","disk"],"ignored":1}},
            {"event_type":"EVENT_BLOCK_ADD","block_add":{"blockKey":"-1","uri":"legacy://uri","medium":"mem","specs":[{"name":"tp0","uri":"event_report://host/mem","checksum":"0"},{"name":"tp1","uri":"event_report://host/mem?part=1","checksum":"crc64:0000deadbeef"}]}},
            {"event_type":3,"blockDelete":{"block_key":"2","medium":"disk","specNames":["tp0","tp1"]}},
            {"event_type":"EVENT_HOST_DOWN","hostDown":{"ignored":{"nested":true}}},
            {"event_type":"EVENT_HEARTBEAT","heartbeat":{"systemStatus":{"state":"ready","load":"7"}}},
            {"event_type":"EVENT_BLOCK_SNAPSHOT","blockSnapshot":{"medium":"legacy","blocks":[{"blockKey":"3","medium":"mem","specs":[{"name":"tp0","uri":"event_report://host/mem?block=3","checksum":"sha256:abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"}]}]}}
        ],
        "storageType":8,
        "ignored_top_level":{"deep":[1,2,3]}
    })json";

    proto::meta::ReportEventRequest generic;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &generic));

    proto::meta::ReportEventRequest fast;
    fast.set_trace_id("must-be-cleared");
    ASSERT_TRUE(ReportEventJsonParser::TryFromJson(json, &fast));
    EXPECT_EQ("00000000-0000-4000-8000-000000000001", fast.client_id());
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, fast));

    const std::string prefix = "ignored-prefix";
    const std::string backing = prefix + json + "!invalid-trailing-bytes";
    const std::string_view bounded(backing.data() + prefix.size(), json.size());
    proto::meta::ReportEventRequest bounded_fast;
    ASSERT_TRUE(ReportEventJsonParser::TryFromJson(bounded, &bounded_fast));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, bounded_fast));

    std::string mutable_small = json;
    proto::meta::ReportEventRequest mutable_small_fast;
    ASSERT_TRUE(ReportEventJsonParser::FromMutableNullTerminatedJson(
        mutable_small.data(), mutable_small.size(), &mutable_small_fast));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, mutable_small_fast));

    // Force the HTTP-only in-situ path with the same complete event matrix.
    // The existing small body above exercises the immutable compatibility
    // path, while production ReportEvent batches are normally larger than the
    // 32-KiB threshold and mutate cinatra's request-owned buffer directly.
    std::string large_json = json;
    ASSERT_EQ('}', large_json.back());
    large_json.pop_back();
    large_json += R"json(,"ignored_large_padding":")json";
    large_json.append(40 * 1024, 'p');
    large_json += R"json("})json";
    proto::meta::ReportEventRequest generic_large;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(large_json, &generic_large));
    std::string mutable_large = large_json;
    proto::meta::ReportEventRequest mutable_large_fast;
    ASSERT_TRUE(ReportEventJsonParser::FromMutableNullTerminatedJson(
        mutable_large.data(), mutable_large.size(), &mutable_large_fast));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic_large, mutable_large_fast));
    EXPECT_NE(large_json, mutable_large);
}

TEST_F(ProtoMessageJsonUtilTest, TestReportEventFastJsonParserFallsBackForCompatibleRareShapes) {
    const std::string json = R"json({
        "trace_id":null,
        "instance_id":"fallback-instance",
        "host_ip_port":"host:8080",
        "events":[{"event_type":"FUTURE_EVENT_NAME","heartbeat":{"system_status":{}}}],
        "storage_type":"ST_EVENT_REPORT_L2"
    })json";

    proto::meta::ReportEventRequest fast_attempt;
    EXPECT_FALSE(ReportEventJsonParser::TryFromJson(json, &fast_attempt));

    proto::meta::ReportEventRequest generic;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &generic));
    proto::meta::ReportEventRequest with_fallback;
    ASSERT_TRUE(ReportEventJsonParser::FromJson(json, &with_fallback));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, with_fallback));
    EXPECT_EQ(proto::meta::EVENT_UNSPECIFIED, with_fallback.events(0).event_type());

    std::string mutable_json = json;
    mutable_json.pop_back();
    mutable_json += R"json(,"ignored_padding":")json";
    mutable_json.append(40 * 1024, 'p');
    mutable_json += R"json("})json";
    proto::meta::ReportEventRequest generic_large;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(mutable_json, &generic_large));
    proto::meta::ReportEventRequest mutable_with_fallback;
    ASSERT_TRUE(ReportEventJsonParser::FromMutableNullTerminatedJson(
        mutable_json.data(), mutable_json.size(), &mutable_with_fallback));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic_large, mutable_with_fallback));

    EXPECT_FALSE(ReportEventJsonParser::FromJson("{\"events\":[", &with_fallback));
    EXPECT_FALSE(ReportEventJsonParser::FromJson("{}", nullptr));
}

TEST_F(ProtoMessageJsonUtilTest, TestReportEventFastJsonParserValidatesNonAsciiInput) {
    const std::string unicode_json = R"json({
        "trace_id":"追踪",
        "instance_id":"实例",
        "host_ip_port":"host:8080",
        "events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{
            "block_key":"1","medium":"内存","specs":[{"name":"分片","uri":"event_report://host/内存?标签=值"}]
        }}],
        "storage_type":"ST_EVENT_REPORT_L2"
    })json";
    proto::meta::ReportEventRequest generic;
    proto::meta::ReportEventRequest fast;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(unicode_json, &generic));
    ASSERT_TRUE(ReportEventJsonParser::TryFromJson(unicode_json, &fast));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, fast));

    std::string invalid_json = "{\"trace_id\":\"";
    invalid_json.push_back(static_cast<char>(0xff));
    invalid_json += "\",\"instance_id\":\"i\",\"host_ip_port\":\"h\",\"events\":[],\"storage_type\":8}";
    EXPECT_FALSE(ReportEventJsonParser::TryFromJson(invalid_json, &fast));
    EXPECT_FALSE(ReportEventJsonParser::FromJson(invalid_json, &fast));
}

TEST_F(ProtoMessageJsonUtilTest, TestReportEventLargeInSituJsonParserPreservesEscapesAndRejectsRawNul) {
    std::string json = R"json({
        "trace_id":"quote:\" slash:\\ newline:\n nul:\u0000 snowman:\u2603",
        "instanceId":"large-insitu-instance",
        "host_ip_port":"host:8080",
        "events":[{"eventType":"EVENT_BLOCK_ADD","blockAdd":{
            "blockKey":"7","medium":"mem","specs":[{
                "name":"spec\u005f0","uri":"event_report://host/mem?escaped=a%5C%22b"
            }]
        }}],
        "storageType":"ST_EVENT_REPORT_L2",
        "ignored_padding":")json";
    json.append(40 * 1024, 'p');
    json += R"json("})json";
    ASSERT_GT(json.size(), 32U * 1024U);

    proto::meta::ReportEventRequest generic;
    proto::meta::ReportEventRequest fast;
    ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &generic));
    for (int iteration = 0; iteration < 4; ++iteration) {
        ASSERT_TRUE(ReportEventJsonParser::TryFromJson(json, &fast));
        EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, fast));
    }

    std::string mutable_json = json;
    proto::meta::ReportEventRequest mutable_fast;
    ASSERT_TRUE(
        ReportEventJsonParser::FromMutableNullTerminatedJson(mutable_json.data(), mutable_json.size(), &mutable_fast));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, mutable_fast));

    std::string non_terminated_view = json + "!";
    proto::meta::ReportEventRequest non_terminated_fast;
    ASSERT_TRUE(ReportEventJsonParser::FromMutableNullTerminatedJson(
        non_terminated_view.data(), json.size(), &non_terminated_fast));
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(generic, non_terminated_fast));
    EXPECT_EQ('!', non_terminated_view[json.size()]);
    EXPECT_NE(std::string::npos, fast.trace_id().find('\0'));
    EXPECT_EQ("spec_0", fast.events(0).block_add().specs(0).name());

    std::string raw_nul = json;
    raw_nul.insert(raw_nul.size() - 1, 1, '\0');
    EXPECT_FALSE(ReportEventJsonParser::TryFromJson(raw_nul, &fast));
    EXPECT_FALSE(ReportEventJsonParser::FromJson(raw_nul, &fast));
    EXPECT_FALSE(ReportEventJsonParser::FromMutableNullTerminatedJson(raw_nul.data(), raw_nul.size(), &fast));
}

TEST_F(ProtoMessageJsonUtilTest, TestReportEventJsonParserCompatibilityCorpusMatchesProtobufParser) {
    struct CompatibilityCase {
        const char *name;
        std::string json;
    };
    const std::vector<CompatibilityCase> cases{
        {"empty", R"json({})json"},
        {"canonical",
         R"json({"trace_id":"t","instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem?size=1"}]}}],"storage_type":"ST_EVENT_REPORT_L2"})json"},
        {"camel_case_and_numeric_enums",
         R"json({"traceId":"t","instanceId":"i","hostIpPort":"h:1","events":[{"eventType":5,"heartbeat":{"systemStatus":{"state":"ready"}}}],"storageType":8})json"},
        {"quoted_numeric_enums",
         R"json({"trace_id":"t","instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"5","heartbeat":{"system_status":{"state":"ready"}}}],"storage_type":"8"})json"},
        {"known_null_fields",
         R"json({"trace_id":null,"instance_id":"i","host_ip_port":"h:1","events":null,"storage_type":null})json"},
        {"unknown_enum_names",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_ADDED_LATER","heartbeat":{"system_status":{}}}],"storage_type":"ST_ADDED_LATER"})json"},
        {"numeric_string_fields",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":18446744073709551615,"medium":"mem","specs":[]}}],"storage_type":8})json"},
        {"checksum_algorithm_prefix",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem","checksum":"crc64:0000deadbeef"}]}}],"storage_type":8})json"},
        {"checksum_arbitrary_precision_text",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem","checksum":"18446744073709551616000000000000000000"}]}}],"storage_type":8})json"},
        {"checksum_wrong_type",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem","checksum":true}]}}],"storage_type":8})json"},
        {"checksum_numeric_value",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem","checksum":123}]}}],"storage_type":8})json"},
        {"checksum_empty_string",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem","checksum":""}]}}],"storage_type":8})json"},
        {"checksum_escaped_text",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem","checksum":"校验:a\u0000b\"\\\n"}]}}],"storage_type":8})json"},
        {"duplicate_checksums",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":"EVENT_BLOCK_ADD","block_add":{"block_key":"1","medium":"mem","specs":[{"name":"tp0","uri":"event_report://h:1/mem","checksum":"7","checksum":"8"}]}}],"storage_type":8})json"},
        {"duplicate_aliases",
         R"json({"trace_id":"first","traceId":"second","instance_id":"i","host_ip_port":"h:1","events":[],"storage_type":8})json"},
        {"duplicate_map_keys",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":5,"heartbeat":{"system_status":{"state":"first","state":"second"}}}],"storage_type":8})json"},
        {"escaped_duplicate_map_keys",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":5,"heartbeat":{"system_status":{"state":"first","\u0073tate":"second"}}}],"storage_type":8})json"},
        {"unknown_numeric_enums",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":99,"heartbeat":{}}],"storage_type":99})json"},
        {"multiple_oneof_members",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":2,"heartbeat":{},"block_add":{"block_key":"1","medium":"mem","specs":[]}}],"storage_type":8})json"},
        {"payload_before_event_type",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"block_add":{"specs":[{"uri":"event_report://h:1/mem","name":"tp0"}],"medium":"mem","block_key":"1"},"event_type":2}],"storage_type":8})json"},
        {"duplicate_nested_field_aliases",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":2,"block_add":{"block_key":"1","blockKey":"2","medium":"mem","specs":[]}}],"storage_type":8})json"},
        {"duplicate_unknown_members",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[],"storage_type":8,"future":1,"future":2})json"},
        {"unknown_nested_values",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[{"event_type":4,"host_down":{"future":{"array":[1,true,null,{"x":"y"}]}}}],"storage_type":8,"future_top":{"deep":{"value":1}}})json"},
        {"escaped_unicode",
         R"json({"trace_id":"pair:\ud83d\ude80 nul:\u0000","instance_id":"\u5b9e\u4f8b","host_ip_port":"h:1","events":[{"event_type":1,"node_register":{"mediums":["m\u00e9m"]}}],"storage_type":8})json"},
        {"unpaired_surrogate",
         R"json({"trace_id":"bad:\ud800","instance_id":"i","host_ip_port":"h:1","events":[],"storage_type":8})json"},
        {"wrong_known_field_types",
         R"json({"trace_id":7,"instance_id":"i","host_ip_port":"h:1","events":{},"storage_type":true})json"},
        {"null_oneof_and_repeated_entries",
         R"json({"instance_id":"i","host_ip_port":"h:1","events":[null,{"event_type":2,"block_add":null},{"event_type":2,"block_add":{"block_key":"1","medium":"mem","specs":[null]}}],"storage_type":8})json"},
    };

    for (const auto &test_case : cases) {
        SCOPED_TRACE(test_case.name);
        proto::meta::ReportEventRequest protobuf_parsed;
        const bool protobuf_ok = ProtobufFromJson(test_case.json, &protobuf_parsed);

        // The fast codec may conservatively reject a compatible shape, but it
        // must never accept input with semantics different from protobuf.
        proto::meta::ReportEventRequest fast_codec_parsed;
        const bool fast_codec_ok = FastProtoJsonCodec::TryFromJson(test_case.json, &fast_codec_parsed);
        if (fast_codec_ok) {
            ASSERT_TRUE(protobuf_ok);
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_parsed, fast_codec_parsed));
        }

        proto::meta::ReportEventRequest generic;
        const bool generic_ok = ProtoMessageJsonUtil::FromJson(test_case.json, &generic);
        EXPECT_EQ(protobuf_ok, generic_ok);
        if (protobuf_ok && generic_ok) {
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_parsed, generic));
        }

        proto::meta::ReportEventRequest compatible;
        compatible.set_trace_id("must-be-cleared");
        const bool compatible_ok = ReportEventJsonParser::FromJson(test_case.json, &compatible);
        EXPECT_EQ(protobuf_ok, compatible_ok);
        if (protobuf_ok && compatible_ok) {
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_parsed, compatible));
        }

        // Exercise the HTTP-only in-situ path as well. Appending an ignored
        // field keeps the protobuf meaning unchanged while forcing the body
        // above the mutable parser's 32-KiB threshold. This is especially
        // important for rare shapes: after RapidJSON mutates the source, the
        // compatibility fallback must reconstruct exactly the same protobuf
        // semantics from the complete DOM.
        ASSERT_FALSE(test_case.json.empty());
        ASSERT_EQ('}', test_case.json.back());
        std::string large_json = test_case.json;
        large_json.pop_back();
        if (large_json.back() != '{') {
            large_json.push_back(',');
        }
        large_json += R"json("ignored_padding":")json";
        large_json.append(40 * 1024, 'p');
        large_json += R"json("})json";

        proto::meta::ReportEventRequest protobuf_large;
        const bool protobuf_large_ok = ProtobufFromJson(large_json, &protobuf_large);
        EXPECT_EQ(protobuf_ok, protobuf_large_ok);

        proto::meta::ReportEventRequest fast_codec_large;
        const bool fast_codec_large_ok = FastProtoJsonCodec::TryFromJson(large_json, &fast_codec_large);
        if (fast_codec_large_ok) {
            ASSERT_TRUE(protobuf_large_ok);
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_large, fast_codec_large));
        }

        proto::meta::ReportEventRequest generic_large;
        const bool generic_large_ok = ProtoMessageJsonUtil::FromJson(large_json, &generic_large);
        EXPECT_EQ(protobuf_large_ok, generic_large_ok);
        if (protobuf_large_ok && generic_large_ok) {
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_large, generic_large));
        }

        proto::meta::ReportEventRequest mutable_compatible;
        const bool mutable_ok = ReportEventJsonParser::FromMutableNullTerminatedJson(
            large_json.data(), large_json.size(), &mutable_compatible);
        EXPECT_EQ(protobuf_large_ok, mutable_ok);
        if (protobuf_large_ok && mutable_ok) {
            EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(protobuf_large, mutable_compatible));
        }
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFromJsonEnum) {
    { // normal
        EnumMessage msg;
        std::string json("{\"enumValue\":\"TEST_ENUM_1\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(TEST_ENUM_1, msg.enumvalue());
    }
    { // unspecified
        EnumMessage msg;
        std::string json("{\"enumValue\":\"TEST_ENUM_NOT_EXIST\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(TEST_NUM_UNSPECIFIED, msg.enumvalue());
    }
    { // unspecified
        EnumMessage msg;
        std::string json("{\"not_exist\":\"TEST_ENUM_NOT_EXIST\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(TEST_NUM_UNSPECIFIED, msg.enumvalue());
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFromJsonOneOf) {
    {
        OneOfMeaaage msg;
        std::string json("{\"v1\":\"11\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(11, msg.v1());
        ASSERT_TRUE(msg.has_v1());
        ASSERT_FALSE(msg.has_v2());
        ASSERT_FALSE(msg.has_v3());
    }
    {
        OneOfMeaaage msg;
        std::string json("{\"v2\":\"22\"}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(22, msg.v2());
        ASSERT_FALSE(msg.has_v1());
        ASSERT_TRUE(msg.has_v2());
        ASSERT_FALSE(msg.has_v3());
    }
    {
        OneOfMeaaage msg;
        std::string json("{\"v3\":{\"int32Value\":111,\"uint32Value\":222,\"stringValue\":\"hello\"}}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(111, msg.v3().int32value());
        ASSERT_EQ(222, msg.v3().uint32value());
        ASSERT_EQ(std::string("hello"), msg.v3().stringvalue());
        ASSERT_FALSE(msg.has_v1());
        ASSERT_FALSE(msg.has_v2());
        ASSERT_TRUE(msg.has_v3());
    }
    {
        OneOfMeaaage msg;
        std::string json("{}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_FALSE(msg.has_v1());
        ASSERT_FALSE(msg.has_v2());
        ASSERT_FALSE(msg.has_v3());
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFromJsonOneOfError) {
    {
        OneOfMeaaage msg;
        std::string json("{\"v1\":\"11\", \"v2\":\"22\"}");
        ASSERT_FALSE(ProtoMessageJsonUtil::FromJson(json, &msg));
    }
    {
        OneOfMeaaage msg;
        std::string json("{\"v1\":\"11\", \"v3\":{\"int32Value\":111,\"uint32Value\":222,"
                         "\"stringValue\":\"hello\"}}");
        ASSERT_FALSE(ProtoMessageJsonUtil::FromJson(json, &msg));
    }
}

TEST_F(ProtoMessageJsonUtilTest, TestFromJsonRepeated) {
    {
        RepeatMessage msg;
        std::string json("{\"int32Vec\":[1,2]}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(2, msg.int32vec_size());
        ASSERT_EQ(1, msg.int32vec(0));
        ASSERT_EQ(2, msg.int32vec(1));
        ASSERT_EQ(0, msg.simplemsgvec_size());
        ASSERT_EQ(0, msg.enummsgvec_size());
        ASSERT_EQ(0, msg.oneofvec_size());
    }
    {
        RepeatMessage msg;
        std::string json("{\"int32Vec\":[1],\"simpleMsgVec\":[{}]}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(1, msg.int32vec_size());
        ASSERT_EQ(1, msg.int32vec(0));
        ASSERT_EQ(1, msg.simplemsgvec_size());
    }
    {
        RepeatMessage msg;
        std::string json("{\"int32Vec\":[1],\"simpleMsgVec\":[{\"int32Value\":100},{\"doubleValue\":111.111}]}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(1, msg.int32vec_size());
        ASSERT_EQ(1, msg.int32vec(0));
        ASSERT_EQ(2, msg.simplemsgvec_size());
        ASSERT_EQ(100, msg.simplemsgvec(0).int32value());
        ASSERT_EQ(0, msg.simplemsgvec(0).doublevalue());
        ASSERT_EQ(0, msg.simplemsgvec(1).int32value());
        ASSERT_EQ(111.111, msg.simplemsgvec(1).doublevalue());
    }
    {
        RepeatMessage msg;
        std::string json(
            "{\"int32Vec\":[1],\"simpleMsgVec\":[{\"int32Value\":100},{}],\"enumMsgVec\":[{\"enumValue\":\"TEST_"
            "ENUM_2\"},{\"enumValue\":\"TEST_ENUM_3\"}]}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(1, msg.int32vec_size());
        ASSERT_EQ(1, msg.int32vec(0));
        ASSERT_EQ(2, msg.simplemsgvec_size());
        ASSERT_EQ(100, msg.simplemsgvec(0).int32value());
        ASSERT_EQ(0, msg.simplemsgvec(0).doublevalue());
        ASSERT_EQ(0, msg.simplemsgvec(1).int32value());
        ASSERT_EQ(0, msg.simplemsgvec(1).doublevalue());
        ASSERT_EQ(2, msg.enummsgvec_size());
        ASSERT_EQ(TEST_ENUM_2, msg.enummsgvec(0).enumvalue());
        ASSERT_EQ(TEST_ENUM_3, msg.enummsgvec(1).enumvalue());
    }
    {
        RepeatMessage msg;
        std::string json(
            "{\"int32Vec\":[1],\"simpleMsgVec\":[{\"int32Value\":100},{}],\"enumMsgVec\":[{\"enumValue\":\"TEST_"
            "ENUM_2\"},{}],\"oneOfVec\":[{\"v1\":\"1\"},{},{\"v3\":{\"int32Value\":111,\"uint32Value\":222,"
            "\"stringValue\":\"hello\"}}]}");
        ASSERT_TRUE(ProtoMessageJsonUtil::FromJson(json, &msg));
        ASSERT_EQ(1, msg.int32vec_size());
        ASSERT_EQ(1, msg.int32vec(0));
        ASSERT_EQ(2, msg.simplemsgvec_size());
        ASSERT_EQ(100, msg.simplemsgvec(0).int32value());
        ASSERT_EQ(0, msg.simplemsgvec(0).doublevalue());
        ASSERT_EQ(0, msg.simplemsgvec(1).int32value());
        ASSERT_EQ(0, msg.simplemsgvec(1).doublevalue());
        ASSERT_EQ(2, msg.enummsgvec_size());
        ASSERT_EQ(TEST_ENUM_2, msg.enummsgvec(0).enumvalue());
        ASSERT_EQ(TEST_NUM_UNSPECIFIED, msg.enummsgvec(1).enumvalue());
        ASSERT_EQ(3, msg.oneofvec_size());
        {
            ASSERT_TRUE(msg.oneofvec(0).has_v1());
            ASSERT_FALSE(msg.oneofvec(0).has_v2());
            ASSERT_FALSE(msg.oneofvec(0).has_v3());
            ASSERT_EQ(1, msg.oneofvec(0).v1());
        }
        {
            ASSERT_FALSE(msg.oneofvec(1).has_v1());
            ASSERT_FALSE(msg.oneofvec(1).has_v2());
            ASSERT_FALSE(msg.oneofvec(1).has_v3());
        }
        {
            ASSERT_FALSE(msg.oneofvec(2).has_v1());
            ASSERT_FALSE(msg.oneofvec(2).has_v2());
            ASSERT_TRUE(msg.oneofvec(2).has_v3());
            ASSERT_EQ(111, msg.oneofvec(2).v3().int32value());
            ASSERT_EQ(222, msg.oneofvec(2).v3().uint32value());
            ASSERT_EQ("hello", msg.oneofvec(2).v3().stringvalue());
        }
    }
}

} // namespace kv_cache_manager

namespace kv_cache_manager {

TEST_F(ProtoMessageJsonUtilTest, TestSwaModelDeploymentAndQueryTypeConversion) {
    proto::meta::RegisterInstanceRequest request;
    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(
        R"({"default_query_type":"QT_PREFIX_MATCH_WITH_SWA","model_deployment":{"model_name":"swa","dtype":"fp16","sliding_window_tokens":"192"}})",
        &request));
    EXPECT_EQ(proto::meta::QT_PREFIX_MATCH_WITH_SWA, request.default_query_type());
    ModelDeployment model;
    ProtoConvert::ModelDeploymentFromProto(&request.model_deployment(), model);
    EXPECT_EQ(192, model.sliding_window_tokens());
    proto::admin::ModelDeployment admin_model;
    ProtoConvert::ModelDeploymentToProto(model, &admin_model);
    EXPECT_EQ(192, admin_model.sliding_window_tokens());
    ModelDeployment restored;
    ProtoConvert::ModelDeploymentFromProto(&admin_model, restored);
    EXPECT_EQ(model, restored);
    proto::meta::ModelDeployment meta_model;
    ProtoConvert::ModelDeploymentToProto(restored, &meta_model);
    EXPECT_TRUE(google::protobuf::util::MessageDifferencer::Equals(request.model_deployment(), meta_model));

    proto::meta::GetHostCacheStateRequest query;
    ASSERT_TRUE(FastProtoJsonCodec::TryFromJson(R"({"query_type":"QT_PREFIX_MATCH_WITH_SWA"})", &query));
    EXPECT_EQ(proto::meta::QT_PREFIX_MATCH_WITH_SWA, query.query_type());
    proto::admin::InstanceInfo admin_instance;
    admin_instance.set_default_query_type(proto::admin::QT_PREFIX_MATCH_WITH_SWA);
    std::string json;
    ASSERT_TRUE(FastProtoJsonCodec::TryToJson(admin_instance, json));
    EXPECT_NE(std::string::npos, json.find("QT_PREFIX_MATCH_WITH_SWA"));
}

TEST_F(ProtoMessageJsonUtilTest, TestCrossNodeMambaQueryTypeConversion) {
    proto::meta::GetHostCacheStateRequest query;
    ASSERT_TRUE(
        FastProtoJsonCodec::TryFromJson(R"({"query_type":"QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP"})", &query));
    EXPECT_EQ(proto::meta::QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP, query.query_type());
    proto::meta::GetHostCacheStateRequest parsed;
    ASSERT_TRUE(parsed.ParseFromString(query.SerializeAsString()));
    EXPECT_EQ(6, parsed.query_type());

    proto::admin::InstanceInfo instance;
    instance.set_default_query_type(proto::admin::QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP);
    EXPECT_EQ(6, instance.default_query_type());
    std::string json;
    ASSERT_TRUE(FastProtoJsonCodec::TryToJson(instance, json));
    EXPECT_NE(std::string::npos, json.find("QT_PREFIX_MATCH_WITH_MAMBA_CROSS_NODE_TP"));
}

TEST_F(ProtoMessageJsonUtilTest, TestModelDeploymentUseEaglePopConversion) {
    ModelDeployment default_model_deployment;
    EXPECT_FALSE(default_model_deployment.use_eagle_pop());

    proto::meta::ModelDeployment proto_model_deployment;
    proto_model_deployment.set_model_name("m");
    proto_model_deployment.set_dtype("fp8");
    proto_model_deployment.set_use_eagle_pop(false);

    ModelDeployment model_deployment;
    ProtoConvert::ModelDeploymentFromProto(&proto_model_deployment, model_deployment);
    EXPECT_FALSE(model_deployment.use_eagle_pop());

    ProtoConvert::ModelDeploymentToProto(model_deployment, &proto_model_deployment);
    EXPECT_FALSE(proto_model_deployment.use_eagle_pop());

    proto_model_deployment.set_use_eagle_pop(true);
    ProtoConvert::ModelDeploymentFromProto(&proto_model_deployment, model_deployment);
    EXPECT_TRUE(model_deployment.use_eagle_pop());
}

} // namespace kv_cache_manager
