package(default_visibility = ["//visibility:public"])

cc_library(
    name = "simple_kv_cache_item",
    srcs = ["simple_kv_cache_item.cc"],
    hdrs = ["simple_kv_cache_item.h"],
    deps = [
        "//src/master/common:lru_cache",
        "//src/master/common:standard_uri",
        "//src/master/data_storage:snapshot_uri_utils",
        "//src/master/meta:types",
    ],
)

cc_library(
    name = "simple_kv_cache_backend",
    srcs = ["simple_kv_cache_backend.cc"],
    hdrs = ["simple_kv_cache_backend.h"],
    deps = [
        ":simple_kv_cache_item",
        "//src/master/common:lru_cache",
        "//src/master/common:standard_uri",
        "//src/master/config",
        "//src/master/meta:common",
        "//src/master/meta:meta_cache_base_backend",
    ],
)
