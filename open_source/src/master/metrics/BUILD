package(default_visibility = ["//visibility:public"])

cc_library(
    name = "reporter",
    srcs = ["metrics_extension.cc"],
    deps = ["@//src/master/metrics:metrics_reporter"],
)

cc_library(
    name = "optimizer",
    srcs = ["optimizer_extension.cc"],
    deps = [
        "@//src/master/optimizer/metrics:extension_api",
    ],
)
