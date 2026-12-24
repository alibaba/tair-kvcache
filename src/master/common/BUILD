load("//bazel:distribution_profile.bzl", "distribution_profile_cc")
load("//bazel:version.bzl", "version_info_cc")

package(default_visibility = ["//visibility:public"])

cc_library(
    name = "lite_thread_pool",
    srcs = ["lite_thread_pool.cc"],
    hdrs = ["lite_thread_pool.h"],
)

cc_library(
    name = "bounded_parallel",
    hdrs = ["bounded_parallel.h"],
    deps = [
        ":common",
        ":distribution_profile",
        "@havenask//aios/autil:thread",
    ],
)

distribution_profile_cc(
    name = "distribution_profile_generated",
)

cc_library(
    name = "distribution_profile",
    srcs = ["distribution_profile.cc"],
    hdrs = ["distribution_profile.h"],
    deps = [
        ":distribution_profile_generated",
    ],
)

version_info_cc(
    name = "build_version",
)

config_setting(
    name = "client_only_header",
    values = {"define": "CLIENT_ONLY_HEADER=true"},
)

cc_library(
    name = "kv_meta_constants",
    hdrs = ["kv_meta_constants.h"],
)

# TODO(qisa.cb) 目标太杂了，需要归类一下
cc_library(
    name = "common",
    srcs = [
    ],
    hdrs = [
        "common.h",
        "error_code.h",
    ],
    deps = [
        ":jsonizable",
        ":kv_meta_constants",
        ":logger",
        ":request_context",
        ":string_util",
    ],
)

cc_library(
    name = "utils",
    deps = [
        ":common_util",
        ":env_util",
        ":hash_util",
        ":net_util",
        ":string_util",
        ":timestamp_util",
    ],
)

cc_library(
    name = "env_util",
    srcs = [
        "env_util.cc",
    ],
    hdrs = [
        "env_util.h",
    ],
    deps = [
        ":distribution_profile",
    ] + select({
        "client_only_header": [
            "@havenask//aios/autil:kvcm_client_patch_autil_header",
        ],
        "//conditions:default": [
            "@havenask//aios/autil:string_helper",
        ],
    }),
)

cc_library(
    name = "hash_util",
    hdrs = [
        "hash_util.h",
    ],
)

cc_library(
    name = "memory_util",
    srcs = [
        "memory_util.cc",
    ],
    hdrs = [
        "memory_util.h",
    ],
)

cc_library(
    name = "scoped_jemalloc_arena_rotation",
    srcs = ["scoped_jemalloc_arena_rotation.cc"],
    hdrs = ["scoped_jemalloc_arena_rotation.h"],
    linkopts = ["-ldl"],
    deps = [":logger"],
)

cc_library(
    name = "logger",
    srcs = [
        "logger.cc",
    ],
    hdrs = [
        "logger.h",
    ],
    deps = [
        ":distribution_profile",
        ":env_util",
    ] + select({
        "client_only_header": [
            "@havenask//aios/alog:kvcm_client_patch_alog_header",
        ],
        "//conditions:default": [
            "@havenask//aios/alog",
        ],
    }),
)

cc_library(
    name = "crash_handler",
    srcs = [
        "crash_handler.cc",
    ],
    hdrs = [
        "crash_handler.h",
    ],
    linkopts = [
        "-rdynamic",
    ],
    deps = [
        ":build_version",
        ":distribution_profile",
    ],
)

cc_library(
    name = "jsonizable",
    srcs = [
        "jsonizable.cc",
    ],
    hdrs = [
        "jsonizable.h",
    ],
    deps = [
        ":logger",
        "@rapidjson",
    ],
)

cc_library(
    name = "unittest",
    testonly = True,
    hdrs = [
        "unittest.h",
    ],
    deps = [
        ":logger",
        ":timestamp_util",
        "@com_google_googletest//:gtest",
    ],
)

cc_library(
    name = "net_util",
    srcs = [
        "net_util.cc",
    ],
    hdrs = [
        "net_util.h",
    ],
    deps = [
    ],
)

cc_library(
    name = "common_util",
    srcs = [
        "common_util.cc",
    ],
    hdrs = [
        "common_util.h",
    ],
    deps = [
    ],
)

cc_library(
    name = "string_util",
    srcs = [
        "string_util.cc",
    ],
    hdrs = [
        "string_util.h",
    ],
    deps = [
    ],
)

cc_library(
    name = "timestamp_util",
    srcs = [
        "timestamp_util.cc",
    ],
    hdrs = [
        "timestamp_util.h",
    ],
    deps = [
        "@com_google_absl//absl/time:time",
    ],
)

cc_library(
    name = "request_context",
    srcs = [
        "request_context.cc",
    ],
    hdrs = [
        "request_context.h",
    ],
    deps = [
        ":string_util",
        ":tracer",
        "//src/master/metrics:metrics_collector",
    ],
)

cc_library(
    name = "concurrent_hash_map",
    srcs = [
    ],
    hdrs = [
        "concurrent_hash_map.h",
    ],
    deps = [
    ],
)

cc_library(
    name = "lock_free_thread_pool",
    srcs = ["lock_free_thread_pool.cc"],
    hdrs = ["lock_free_thread_pool.h"],
    deps = [":logger"] + select({
        ":client_only_header": [
            "@havenask//aios/autil:kvcm_client_patch_autil_header",
        ],
        "//conditions:default": [
            "@havenask//aios/autil:lock_free",
        ],
    }),
)

cc_library(
    name = "loop_thread",
    srcs = [
        "loop_thread.cc",
    ],
    hdrs = [
        "loop_thread.h",
    ],
    deps = [
    ],
)

cc_library(
    name = "lru_cache",
    srcs = [
    ],
    hdrs = [
    ],
    deps = [
        "//src/master/common/cache",
    ],
)

cc_library(
    name = "standard_uri",
    srcs = [
        "standard_uri.cc",
    ],
    hdrs = [
        "standard_uri.h",
    ],
    deps = [
        ":string_util",
    ],
)

cc_library(
    name = "nacos_config_client",
    srcs = ["nacos_config_client.cc"],
    hdrs = ["nacos_config_client.h"],
    deps = [
        ":common",
        ":standard_uri",
        "@httplib",
    ],
)

cc_library(
    name = "redis_client",
    srcs = [
        "redis_client.cc",
    ],
    hdrs = [
        "redis_client.h",
    ],
    deps = [
        ":common",
        ":env_util",
        ":standard_uri",
        "@hiredis",
    ],
)

cc_library(
    name = "redis_client_ext",
    srcs = [
        "redis_client_ext.cc",
    ],
    hdrs = [
        "redis_client_ext.h",
    ],
    deps = [
        ":redis_client",
        "@hiredis",
    ],
)

cc_library(
    name = "tracer",
    srcs = [
    ],
    hdrs = [
        "tracer.h",
    ],
    deps = [
        ":jsonizable",
        ":timestamp_util",
    ],
)

cc_library(
    name = "client_pool",
    hdrs = [
        "client_pool.h",
    ],
)

cc_library(
    name = "service_discovery",
    srcs = [
        "service_discovery.cc",
    ],
    hdrs = [
        "service_discovery.h",
    ],
    deps = [
        ":logger",
    ],
)

cc_library(
    name = "service_discovery_url",
    srcs = [
        "service_discovery_url.cc",
    ],
    hdrs = [
        "service_discovery_url.h",
    ],
    deps = [
        ":logger",
    ],
)

cc_library(
    name = "static_service_discovery",
    srcs = [
        "static_service_discovery.cc",
    ],
    hdrs = [
        "static_service_discovery.h",
    ],
    deps = [
        ":logger",
        ":service_discovery",
    ],
)

cc_library(
    name = "service_discovery_extension_api",
    hdrs = ["service_discovery_extension.h"],
)

cc_library(
    name = "no_service_discovery_extension",
    srcs = ["service_discovery_extension.cc"],
    deps = [":logger", ":service_discovery_extension_api", ":service_discovery", ":service_discovery_url"],
)

label_flag(
    name = "service_discovery_extension_impl",
    build_setting_default = ":no_service_discovery_extension",
)

cc_library(
    name = "service_discovery_factory",
    srcs = [
        "service_discovery_factory.cc",
    ],
    hdrs = [
        "service_discovery_factory.h",
    ],
    deps = [
        ":logger",
        ":service_discovery",
        ":service_discovery_url",
        ":static_service_discovery",
        ":service_discovery_extension_api",
        ":service_discovery_extension_impl",
    ],
)
