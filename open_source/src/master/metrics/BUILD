package(default_visibility = ["//visibility:public"])

cc_library(
    name = "reporter",
    srcs = ["metrics_extension.cc"],
    deps = ["@kv_cache_manager//src/master/metrics:metrics_reporter"],
)

cc_library(
    name = "optimizer",
    srcs = ["optimizer_extension.cc"],
    deps = [
        "@kv_cache_manager//src/master/optimizer/metrics:extension_api",
    ],
)
