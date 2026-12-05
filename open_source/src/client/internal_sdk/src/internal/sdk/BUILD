cc_library(
    name = "tair_mempool_sdk",
    strip_include_prefix = "/open_source",
    srcs = ["tair_mempool_sdk.cc"],
    hdrs = ["tair_mempool_sdk.h"],
    visibility = ["//visibility:public"],
    deps = [
        "@kv_cache_manager//kv_cache_manager/client/src/internal/sdk:sdk_common",
        "@kv_cache_manager//src/master/common",
    ],
)

cc_library(
    name = "sdk_extension",
    srcs = ["sdk_extension.cc"],
    visibility = ["//visibility:public"],
    deps = [
        ":tair_mempool_sdk",
        "@kv_cache_manager//kv_cache_manager/client/src/internal/sdk:sdk_extension_api",
    ],
)
