package(default_visibility = ["//bazel:layer_data_storage_visibility"])

cc_library(
    name = "spec_storage_extension",
    srcs = ["spec_storage_extension.cc"],
    deps = ["@kv_cache_manager//src/master/data_storage:location_spec_storage_api"],
)

cc_library(
    name = "backend_factory",
    srcs = ["backend_factory.cc"],
    defines = select({
        "@kv_cache_manager//src/master/data_storage:enable_vcns": ["ENABLE_VCNS=1"],
        "//conditions:default": [],
    }),
    deps = [
        ":tair_mempool",
        "@kv_cache_manager//src/master/data_storage:backend_factory_api",
    ] + select({
        "@kv_cache_manager//src/master/data_storage:enable_vcns": [":vcns_hf3fs"],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "vcns_hf3fs",
    strip_include_prefix = "/open_source",
    srcs = [
        "vcns_hf3fs_backend.cc",
    ],
    hdrs = [
        "vcns_hf3fs_backend.h",
    ],
    target_compatible_with = select({
        "@kv_cache_manager//src/master/data_storage:enable_vcns": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        "@kv_cache_manager//src/master/common",
        "@kv_cache_manager//src/master/data_storage:common_define",
    ],
)

cc_library(
    name = "tair_mempool",
    strip_include_prefix = "/open_source",
    srcs = [
        "tair_mempool_backend.cc",
    ],
    hdrs = [
        "tair_mempool_backend.h",
    ],
    deps = [
        "@kv_cache_manager//src/master/common",
        "@kv_cache_manager//src/master/data_storage:common_define",
    ],
)
