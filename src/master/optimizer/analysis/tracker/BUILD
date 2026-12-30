package(default_visibility = ["//src/master:layer_optimizer_visibility"])

cc_library(
    name = "tracker",
    srcs = [
        "block_lifecycle_tracker.cc",
        "hit_rate_tracker.cc",
        "template_prefix_tracker.cc",
    ],
    hdrs = [
        "block_lifecycle_tracker.h",
        "hit_rate_tracker.h",
        "template_prefix_tracker.h",
    ],
    deps = [
        "//src/master/common:logger",
        "//src/master/optimizer/analysis",
        "//src/master/optimizer/config",
    ],
)
