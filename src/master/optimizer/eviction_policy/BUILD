package(default_visibility = ["//src/master:layer_optimizer_visibility"])

cc_library(
    name = "eviction_policy",
    srcs = [
        "lru.cc",
        "random_lru.cc",
        "leaf_aware_lru.cc",
        "ttl.cc",
        "policy_factory.cc",
    ],
    hdrs = [
        "base.h",
        "common_structure.h",
        "policy_factory.h",
        "lru.h",
        "random_lru.h",
        "leaf_aware_lru.h",
        "ttl.h",
    ],
    deps = [
        "//src/master/meta:cache_location",
        "//src/master/optimizer/config",
        "//src/master/common:logger",
    ],
)
