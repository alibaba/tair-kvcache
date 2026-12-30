package(default_visibility = ["//src/master:layer_optimizer_visibility"])

cc_library(
    name = "manager",
    srcs = [
        "optimizer_manager.cc",
        "optimizer_runner.cc",
        "eviction_manager.cc",
        "optimizer_loader.cc",
        "indexer_manager.cc",
    ],
    hdrs = [
        "optimizer_manager.h",
        "optimizer_runner.h",
        "eviction_manager.h",
        "optimizer_loader.h",
        "indexer_manager.h",
    ],
    deps = [
        "//src/master/optimizer/eviction_policy",
        "//src/master/common:logger",
        "//src/master/optimizer/config",
        "//src/master/optimizer/index",
        "//src/master/optimizer/trace_loader",
        "//src/master/meta:cache_location",
        "//src/master/optimizer/analysis",
        "//src/master/optimizer/analysis/tracker",
    ],
)

cc_library(
    name = "eviction_manager",
    srcs = [
        "eviction_manager.cc",
    ],
    hdrs = [
        "eviction_manager.h",
    ],
    deps = [
        "//src/master/optimizer/eviction_policy",
        "//src/master/common:logger",
        "//src/master/optimizer/config",
        "//src/master/optimizer/index",
    ],
)

cc_library(
    name = "online_optimizer_manager",
    srcs = [
        "online_runtime/online_optimizer_manager.cc",
    ],
    hdrs = [
        "online_runtime/online_optimizer_manager.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/optimizer/config:online_optimizer_config",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "//src/master/optimizer/index:cache_indexer",
        "//src/master/optimizer/index:cache_indexer_factory",
        "//src/master/optimizer/index:ttl_cache_indexer_wrapper",
        "//src/master/optimizer/liteHit:hit_curve",
        "//src/master/optimizer/liteHit:lite_hit",
        "//src/master/optimizer/liteHit:request_preprocess",
        "//src/master/optimizer/metrics:mrc_window",
    ],
)

cc_library(
    name = "lite_hit_offline_runner",
    srcs = [
        "lite_hit_offline_runner.cc",
    ],
    hdrs = [
        "lite_hit_offline_runner.h",
    ],
    deps = [
        ":online_optimizer_manager",
        "//src/master/common",
        "//src/master/optimizer/config:optimizer_lite_hit_config",
        "//src/master/optimizer/config:optimizer_registry_manager",
        "//src/master/optimizer/liteHit:facts_csv",
        "//src/master/optimizer/liteHit:lite_hit",
        "//src/master/optimizer/liteHit:request_preprocess",
        "//src/master/optimizer/liteHit:trace_router",
        "//src/master/optimizer/trace_loader",
    ],
)
