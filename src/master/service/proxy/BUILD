package(default_visibility = ["//visibility:public"])

cc_library(
    name = "meta_route",
    srcs = ["meta_route.cc"],
    hdrs = ["meta_route.h"],
    deps = ["//src/master/protocol/protobuf:service_cc_proto", "//src/master/routing"],
)

cc_library(
    name = "partition_reporter",
    srcs = ["partition_reporter.cc"],
    hdrs = ["partition_reporter.h"],
    deps = [
        "//src/master/common:logger",
        "//src/master/common:service_discovery_factory",
        "//src/master/common:string_util",
        "//src/master/protocol/protobuf:proxy_control_grpc",
        "//src/master/routing",
        "//src/master/service:grpc_wrapper",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_library(
    name = "meta_forwarder",
    srcs = ["broadcast_result.cc", "meta_forwarder.cc"],
    hdrs = ["broadcast_result.h", "meta_forwarder.h"],
    deps = [
        ":meta_route",
        "@rapidjson",
        "//src/master/common:logger",
        "//src/master/common:timestamp_util",
        "//src/master/manager:cache_manager",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/routing",
        "//src/master/service:grpc_wrapper",
    ],
)
