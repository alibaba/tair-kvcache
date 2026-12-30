package(default_visibility = ["//bazel:layer_optimizer_visibility"])

label_flag(
    name = "metrics_extension",
    build_setting_default = "//open_source/src/master/metrics:optimizer",
)

cc_binary(
    name = "optimizer_main",
    srcs = [
        "main.cc",
    ],
    deps = [
        "//src/master/optimizer/manager",
        "//src/master/optimizer/index",
        "//src/master/optimizer/config",
        "//src/master/optimizer/analysis",
        "//src/master/common:logger"
    ],
)

cc_binary(
    name = "lite_hit_main",
    srcs = [
        "lite_hit_main.cc",
    ],
    deps = [
        "//src/master/optimizer/manager:lite_hit_offline_runner",
        "//src/master/optimizer/config:optimizer_lite_hit_config",
        "//src/master/common:logger",
    ],
)

cc_binary(
    name = "lite_hit_facts_query_main",
    srcs = [
        "lite_hit_facts_query_main.cc",
    ],
    deps = [
        "//src/master/optimizer/liteHit:facts_query",
        "//src/master/common:logger",
    ],
)

cc_library(
    name = "config",
    hdrs = [
        "advanced_cache_reclaimer.h",
        "advanced_data_storage_selector.h",
    ],
    srcs = [

    ],
)

cc_library(
    name = "optimizer_call_guard",
    srcs = [
        "service/optimizer_call_guard.cc",
    ],
    hdrs = [
        "service/optimizer_call_guard.h",
    ],
    deps = [
        "//src/master/optimizer/metrics:optimizer_metrics_collector",
        "//src/master/optimizer/metrics:optimizer_metrics_reporter",
        "//src/master/common",
        "@rapidjson",
    ],
)

cc_library(
    name = "optimizer_service_impl",
    srcs = [
        "service/optimizer_service_impl.cc",
    ],
    hdrs = [
        "service/optimizer_service_impl.h",
    ],
    deps = [
        "//src/master/optimizer/manager:online_optimizer_manager",
        ":optimizer_call_guard",
        ":online_optimizer_server_config",
        "//src/master/optimizer/metrics:optimizer_metrics_collector",
        "//src/master/optimizer/metrics:optimizer_metrics_reporter",
        "//src/master/common",
        "//src/master/event:event_publisher",
        "//src/master/event/spec_events",
        "//src/master/optimizer/config:online_optimizer_config",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)

cc_library(
    name = "optimizer_service_grpc",
    srcs = [
        "service/grpc/optimizer_service_grpc.cc",
    ],
    hdrs = [
        "service/grpc/optimizer_service_grpc.h",
    ],
    deps = [
        "//src/master/optimizer/metrics:optimizer_metrics_collector",
        ":optimizer_service_impl",
        "//src/master/common",
        "//src/master/metrics:metrics_registry",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service/util:common",
        "@grpc//:grpc++",
    ],
)

cc_library(
    name = "optimizer_service_http",
    srcs = [
        "service/http/optimizer_service_http.cc",
    ],
    hdrs = [
        "service/http/optimizer_service_http.h",
    ],
    copts = [
        "-std=c++20",
        "-fcoroutines",
    ],
    deps = [
        "//src/master/optimizer/metrics:optimizer_metrics_collector",
        ":optimizer_service_impl",
        "//src/master/common",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/protocol/protobuf:service_cc_proto",
        "//src/master/service/http_service:coro_http_service",
    ],
)

cc_library(
    name = "online_optimizer_server_config",
    srcs = [
        "service/online_optimizer_server_config.cc",
    ],
    hdrs = [
        "service/online_optimizer_server_config.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/common:env_util",
        "//src/master/common:string_util",
    ],
)

cc_library(
    name = "kvcm_event_subscriber",
    srcs = [
        "service/event_subscriber/kvcm_event_subscriber.cc",
    ],
    hdrs = [
        "service/event_subscriber/kvcm_event_subscriber.h",
    ],
    deps = [
        ":online_optimizer_server_config",
        ":optimizer_call_guard",
        "//src/master/optimizer/metrics:optimizer_metrics_collector",
        "//src/master/optimizer/metrics:optimizer_metrics_reporter",
        ":optimizer_service_impl",
        "//src/master/common",
        "//src/master/common:logger",
        "//src/master/common:service_discovery",
        "//src/master/common:service_discovery_factory",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/service/util:common",
        "@grpc//:grpc++",
    ],
)

cc_library(
    name = "online_optimizer_server",
    srcs = [
        "service/online_optimizer_server.cc",
    ],
    hdrs = [
        "service/online_optimizer_server.h",
    ],
    copts = [
        "-std=c++20",
        "-fcoroutines",
    ],
    deps = [
        "//src/master/optimizer/manager:online_optimizer_manager",
        ":kvcm_event_subscriber",
        ":online_optimizer_server_config",
        ":metrics_extension",
        "//src/master/optimizer/metrics:optimizer_metrics_reporter",
        ":optimizer_service_grpc",
        ":optimizer_service_http",
        ":optimizer_service_impl",
        "//src/master/common",
        "//src/master/common:loop_thread",
        "//src/master/event:event_publisher",
        "//src/master/metrics:metrics_registry",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "@grpc//:grpc++",
    ],
)

cc_binary(
    name = "online_optimizer_server_main",
    srcs = [
        "service/online_optimizer_server_main.cc",
    ],
    deps = [
        ":online_optimizer_server",
        "//src/master/common",
    ],
)
