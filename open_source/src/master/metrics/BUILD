package(default_visibility = ["//visibility:private"])

cc_library(
    name = "reporter",
    srcs = ["metrics_extension.cc"],
    # Default implementation for //src/master/metrics:reporter_extension.
    visibility = [
        "//bazel:layer_service_visibility",
        "//src/master/metrics:__pkg__",
    ],
    deps = ["@kv_cache_manager//src/master/metrics:metrics_reporter"],
)

cc_library(
    name = "optimizer",
    srcs = ["optimizer_extension.cc"],
    visibility = ["//bazel:layer_optimizer_visibility"],
    deps = [
        "@kv_cache_manager//src/master/optimizer/metrics:extension_api",
    ],
)
