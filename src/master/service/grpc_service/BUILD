package(default_visibility = ["//bazel:layer_service_visibility"])

cc_library(
    name = "grpc_server_options",
    srcs = ["grpc_server_options.cc"],
    hdrs = ["grpc_server_options.h"],
    deps = [
        "//src/master/common:logger",
        "//src/master/metrics:metrics_collector",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:metrics_reporter",
        "//src/master/service:grpc_wrapper",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_library(
    name = "async_grpc_dispatcher",
    srcs = ["async_grpc_dispatcher.cc"],
    hdrs = ["async_grpc_dispatcher.h"],
    deps = [
        "//src/master/common:logger",
        "//src/master/common:request_context",
        "//src/master/metrics:metrics_registry",
        "//src/master/service:grpc_wrapper",
        "//src/master/service:service_request_executor",
        "//src/master/service/util:common",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_library(
    name = "grpc_service",
    srcs = [
        "admin_service_grpc.cc",
        "debug_service_grpc.cc",
        "kv_meta_service_grpc.cc",
        "meta_service_grpc.cc",
    ],
    # In-process gRPC stub test starts a local gRPC service instance.
    visibility = [
        "//kv_cache_manager/client/src/internal/stub/test:__pkg__",
        "//bazel:layer_service_visibility",
    ],
    hdrs = [
        "admin_service_grpc.h",
        "debug_service_grpc.h",
        "kv_meta_service_grpc.h",
        "meta_service_grpc.h",
    ],
    deps = [
        ":async_grpc_dispatcher",
        "//src/master/common:logger",
        "//src/master/common:request_context",
        "//src/master/common:timestamp_util",
        "//src/master/config",
        "//src/master/manager:cache_manager",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service:admin_service_impl",
        "//src/master/service:debug_service_impl",
        "//src/master/service:kv_meta_service_impl",
        "//src/master/service:meta_request_handler",
        "//src/master/service:meta_service_impl",
        "//src/master/service:meta_service_metrics_base",
        "//src/master/service:service_request_executor",
        "//src/master/service/util:common",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_library(
    name = "optimizer_event_service_grpc",
    srcs = [
        "optimizer_event_service_grpc.cc",
    ],
    hdrs = [
        "optimizer_event_service_grpc.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/common:logger",
        "//src/master/config",
        "//src/master/config:leader_elector_base",
        "//src/master/event/optimizer_stream:subscription_event_sink",
        "//src/master/manager:cache_manager",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service:grpc_wrapper",
        "//src/master/service:service_impl_base",
        "//src/master/service/util:optimizer_event_proto_util",
    ],
)
