package(default_visibility = ["//src/master:layer_service_visibility"])

config_setting(
    name = "client_only_header",
    values = {"define": "CLIENT_ONLY_HEADER=true"},
)

cc_library(
    name = "proto_message_json_util",
    srcs = [
        "fast_proto_json_codec.cc",
        "proto_message_json_util.cc",
    ],
    hdrs = [
        "fast_proto_json_codec.h",
        "proto_message_json_util.h",
    ],
    include_prefix = "service/util",
    # Legacy test-only dependency from instance_group_test.
    visibility = [
        "//src/master:layer_service_visibility",
        "//src/master/config/test:__pkg__",
    ],
    deps = [
        ":grpc_wrapper",
        "//src/master/common",
        "@com_google_protobuf//:protobuf",
        "@rapidjson",
    ],
)

cc_library(
    name = "report_event_body_budget",
    srcs = ["report_event_body_budget.cc"],
    hdrs = ["report_event_body_budget.h"],
    deps = [
        "//src/master/common:memory_util",
        "//src/master/common:timestamp_util",
    ],
)

cc_library(
    name = "report_event_json_parser",
    srcs = ["report_event_json_parser.cc"],
    hdrs = ["report_event_json_parser.h"],
    deps = [
        ":proto_message_json_util",
        "//src/master/protocol/protobuf:service_cc_proto",
        "@rapidjson",
    ],
)

cc_library(
    name = "manager_message_proto_util",
    srcs = ["manager_message_proto_util.cc"],
    hdrs = ["manager_message_proto_util.h"],
    # Documented client stub proto conversion helper + config test usage.
    visibility = [
        "//kv_cache_manager/client/src/internal/stub:__pkg__",
        "//src/master:layer_service_visibility",
        "//src/master/config/test:__pkg__",
    ],
    deps = [
        ":grpc_wrapper",
        "//src/master/common",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/manager:cache_location_view",
        "//src/master/meta:cache_location",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)

cc_library(
    name = "access_log_writer",
    srcs = ["access_log_writer.cc"],
    hdrs = ["access_log_writer.h"],
    deps = [
        "//src/master/common:request_context",
        "//src/master/common:timestamp_util",
        "@rapidjson",
    ],
)

cc_library(
    name = "service_call_guard",
    srcs = ["service_call_guard.cc"],
    hdrs = ["service_call_guard.h"],
    # Legacy test-only dependency from LocalMetricsReporterTest.
    visibility = [
        "//src/master:layer_service_visibility",
        "//src/master/metrics/test:__pkg__",
    ],
    deps = [
        ":access_log_writer",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_reporter",
    ],
)

cc_library(
    name = "optimizer_event_proto_util",
    srcs = ["optimizer_event_proto_util.cc"],
    hdrs = ["optimizer_event_proto_util.h"],
    deps = [
        "//src/master/common",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)

cc_library(
    name = "common",
    srcs = ["common.cc"],
    hdrs = ["common.h"],
    # Reused by online optimizer gRPC/event subscriber targets.
    visibility = [
        "//src/master:layer_service_visibility",
        "//src/master/optimizer:__pkg__",
    ],
    deps = [
        "//src/master/metrics:metrics_collector",
    ],
)

cc_library(
    name = "fault_injector",
    srcs = [
        "fault_injector.cc",
    ],
    hdrs = [
        "fault_injector.h",
    ],
    deps = [
        "//src/master/common:logger",
    ],
)

cc_library(
    name = "grpc_wrapper",
    deps = select({
        "client_only_header": [
            "@grpc//:grpc++_public_hdrs",
        ],
        "//conditions:default": [
            "@grpc//:grpc++",
        ],
    }),
)
