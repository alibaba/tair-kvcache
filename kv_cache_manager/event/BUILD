package(default_visibility = ["//visibility:public"])

cc_library(
    name = "binary_event_writer",
    srcs = [
        "binary_event_writer.cc",
    ],
    hdrs = [
        "binary_event_writer.h",
    ],
    deps = [
        "//kv_cache_manager/common:logger",
        "//kv_cache_manager/protocol/protobuf:event_record_cc_proto",
        "@com_google_protobuf//:protobuf",
        "@zstd_lib//:zstd",
    ],
)

cc_library(
    name = "event_publisher",
    srcs = [
        "event_manager.cc",
        "log_event_publisher.cc",
    ],
    hdrs = [
        "event_manager.h",
        "event_publisher.h",
        "log_event_publisher.h",
    ],
    deps = [
        ":base_event",
        ":binary_event_writer",
        ":event_publishers_config",
        "//kv_cache_manager/common:logger",
        "//kv_cache_manager/common:string_util",
        "//kv_cache_manager/event/spec_events",
        "//kv_cache_manager/protocol/protobuf:event_record_cc_proto",
    ],
)

cc_library(
    name = "base_event",
    srcs = [],
    hdrs = [
        "base_event.h",
    ],
    deps = [
        "//kv_cache_manager/common:jsonizable",
        "//kv_cache_manager/protocol/protobuf:event_record_cc_proto",
    ],
)

cc_library(
    name = "event_publishers_config",
    srcs = [
        "event_publishers_config.cc",
    ],
    hdrs = [
        "event_publishers_config.h",
    ],
    deps = [
        "//kv_cache_manager/common:jsonizable",
    ],
)

cc_library(
    name = "optimizer_event_publisher",
    srcs = [
        "optimizer_event_publisher.cc",
    ],
    hdrs = [
        "optimizer_event_publisher.h",
    ],
    deps = [
        ":base_event",
        ":event_publisher",
        ":event_publishers_config",
        "//kv_cache_manager/common:logger",
        "//kv_cache_manager/event/optimizer_stream:event_sink",
        "//kv_cache_manager/event/spec_events",
        "//kv_cache_manager/protocol/protobuf:service_cc_proto",
    ],
)
