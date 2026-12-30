package(default_visibility = ["//src/master:layer_optimizer_visibility"])

cc_library(
    name = "index",
    srcs = [
        "radix_tree_index.cc",
    ],
    hdrs = [
        "radix_tree_index.h",
    ],
    deps = [
        "//src/master/optimizer/eviction_policy",
        "//src/master/meta:cache_location",
        "//src/master/optimizer/config",
        "//src/master/optimizer/trace_loader",
        "//src/master/optimizer/analysis",
    ],
)

cc_library(
    name = "cache_indexer",
    srcs = [
        "online/lru_cache_indexer.cc",
    ],
    hdrs = [
        "online/cache_indexer.h",
        "online/lru_cache_indexer.h",
    ],
    deps = [
        "//src/master/common:logger",
        "//src/master/common/cache",
    ],
)

cc_library(
    name = "ttl_cache_indexer_wrapper",
    srcs = [
        "online/ttl_cache_indexer_wrapper.cc",
    ],
    hdrs = [
        "online/ttl_cache_indexer_wrapper.h",
    ],
    deps = [
        ":cache_indexer",
        "//src/master/common:timestamp_util",
    ],
)

cc_library(
    name = "cache_indexer_factory",
    srcs = [
        "online/cache_indexer_factory.cc",
    ],
    hdrs = [
        "online/cache_indexer_factory.h",
    ],
    deps = [
        ":cache_indexer",
        ":ttl_cache_indexer_wrapper",
        "//src/master/common:env_util",
        "//src/master/common:logger",
    ],
)
