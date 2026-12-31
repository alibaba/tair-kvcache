# HTTP services can be reused by separately built process extensions.
package(default_visibility = ["//bazel:layer_service_visibility"])

cc_library(
    name = "coro_http_service",
    srcs = [
        "coro_http_service.cc",
    ],
    hdrs = [
        "coro_http_service.h",
    ],
    copts = [
        "-std=c++20",
        "-fcoroutines",
    ],
    include_prefix = "service/http_service",
    # Online optimizer HTTP server reuses only the coroutine HTTP wrapper.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/optimizer:__pkg__",
    ],
    deps = [
        "//src/master/common:logger",
        "//src/master/common:request_context",
        "//src/master/service:service_request_executor",
        "//src/master/service/util:proto_message_json_util",
        "@com_google_protobuf//:protobuf",
        "@com_google_protobuf//:protobuf_headers",
        "@yalantinglibs//:ylt",
    ],
)

cc_library(
    name = "http_service",
    srcs = [
        "admin_service_http.cc",
        "debug_service_http.cc",
        "meta_service_http.cc",
    ],
    hdrs = [
        "admin_service_http.h",
        "debug_service_http.h",
        "meta_service_http.h",
    ],
    copts = [
        "-std=c++20",
        "-fcoroutines",
    ],
    include_prefix = "service/http_service",
    deps = [
        ":coro_http_service",
        "//src/master/common:logger",
        "//src/master/common:request_context",
        "//src/master/config",
        "//src/master/data_storage",
        "//src/master/data_storage:common_define",
        "//src/master/metrics:metrics_registry",
        "//src/master/metrics:prometheus_exporter",
        "//src/master/protocol/protobuf:service_cc_proto",
        "//src/master/service:admin_service_impl",
        "//src/master/service:debug_service_impl",
        "//src/master/service:meta_service_impl",
        "//src/master/service:meta_request_handler",
        "//src/master/service:meta_service_metrics_base",
        "//src/master/service:service_request_executor",
        "//src/master/service/util:proto_message_json_util",
        "//src/master/service/util:report_event_body_budget",
        "//src/master/service/util:report_event_json_parser",
        "@com_google_protobuf//:protobuf",
        "@com_google_protobuf//:protobuf_headers",
        "@rapidjson",
        "@yalantinglibs//:ylt",
    ],
)

cc_test(
    name = "CoroHttpDispatchTest",
    srcs = ["coro_http_dispatch_test.cc"],
    copts = [
        "-std=c++20",
        "-fcoroutines",
    ],
    deps = [
        ":http_service",
        "//src/master/common:unittest",
        "//src/master/config",
        "//src/master/config:coordination_backend",
        "//src/master/config:leader_elector_base",
        "//src/master/manager:cache_manager",
        "//src/master/metrics:metrics_lifecycle",
        "//src/master/metrics:metrics_registry",
        "//src/master/service:meta_service_impl",
        "//src/master/service:service_request_executor",
        "//src/master/service/util:proto_message_json_util",
        "//src/master/service/util:report_event_body_budget",
        "@com_google_protobuf//:protobuf",
        "@yalantinglibs//:ylt",
    ],
)
