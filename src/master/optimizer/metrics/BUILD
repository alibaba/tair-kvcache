package(default_visibility = ["//src/master:layer_optimizer_visibility"])

cc_library(
    name = "mrc_window",
    srcs = ["mrc_window.cc"],
    hdrs = ["mrc_window.h"],
    deps = [
        "//src/master/optimizer/liteHit:hit_curve",
    ],
)

cc_library(
    name = "reuse_interval",
    srcs = ["reuse_interval.cc"],
    hdrs = ["reuse_interval.h"],
)

cc_library(
    name = "optimizer_metrics_collector",
    srcs = ["optimizer_metrics_collector.cc"],
    hdrs = ["optimizer_metrics_collector.h"],
    deps = [
        "//src/master/common",
        "//src/master/metrics:metrics_registry",
        "//src/master/protocol/protobuf:service_cc_proto",
    ],
)

cc_library(
    name = "extension_api",
    hdrs = ["optimizer_metrics_extension.h"],
    deps = ["//src/master/metrics:metrics_registry"],
)

cc_library(
    name = "optimizer_metrics_reporter",
    srcs = ["optimizer_metrics_reporter.cc"],
    hdrs = ["optimizer_metrics_reporter.h"],
    deps = [
        ":optimizer_metrics_collector",
        ":extension_api",
        "//src/master/common",
        "//src/master/common:common_util",
        "//src/master/metrics:metrics_registry",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "//src/master/optimizer/manager:online_optimizer_manager",
    ],
)
