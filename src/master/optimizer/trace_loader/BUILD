package(default_visibility = ["//visibility:public"])

cc_library(
    name = "trace_loader",
    srcs = [
        "standard_trace_loader.cc",
        "trace_util.cc",
    ],
    hdrs = [
        "optimizer_schema_trace.h",
        "standard_trace_loader.h",
        "trace_util.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/meta:cache_location",
    ],
)
