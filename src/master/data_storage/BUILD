package(default_visibility = ["//src/master:layer_data_storage_visibility"])

config_setting(
    name = "enable_mooncake",
    define_values = {"ENABLE_MOONCAKE": "true"},
)

config_setting(
    name = "enable_vcns",
    define_values = {"ENABLE_VCNS": "true"},
)

label_flag(
    name = "backend_factory",
    build_setting_default = "//open_source/src/master/data_storage:backend_factory",
)

label_flag(
    name = "spec_storage_extension",
    build_setting_default = "//open_source/src/master/data_storage:spec_storage_extension",
)

cc_library(
    name = "location_spec_storage_api",
    hdrs = ["location_spec_storage.h"],
)

cc_library(
    name = "location_spec_storage",
    srcs = [
        "event_report_spec_storage.cc",
        "event_report_spec_storage.h",
        "location_spec_storage.cc",
    ],
    deps = [
        ":location_spec_storage_api",
        ":spec_storage_extension",
        "//src/master/common:standard_uri",
    ],
)

cc_library(
    name = "data_storage",
    srcs = [
        "data_storage_manager.cc",
        "dummy_backend.cc",
        "event_report_backend.cc",
        "file_allocation.cc",
        "hf3fs_backend.cc",
        "nfs_backend.cc",
    ] + select({
        ":enable_mooncake": ["mooncake_backend.cc"],
        "//conditions:default": [],
    }),
    hdrs = [
        "data_storage_backend.h",
        "data_storage_manager.h",
        "dummy_backend.h",
        "event_report_backend.h",
        "file_allocation.h",
        "hf3fs_backend.h",
        "nfs_backend.h",
    ] + select({
        ":enable_mooncake": ["mooncake_backend.h"],
        "//conditions:default": [],
    }),
    defines = select({
        ":enable_mooncake": ["ENABLE_MOONCAKE=1"],
        "//conditions:default": [],
    }) + select({
        ":enable_vcns": ["ENABLE_VCNS=1"],
        "//conditions:default": [],
    }),
    deps = [
        "//src/master/common:lite_thread_pool",
        "//src/master/common:loop_thread",
        # 不一定用
        # "//3rdparty/3fs:hf3fs",
        "//src/master/common/hash",  # for xxph3
        ":common_define",
        ":snapshot_uri_utils",
        ":backend_factory_api",
        ":backend_factory",
    ] + select({
        ":enable_mooncake": ["//3rdparty/mooncake:mooncake_client_c"],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "backend_factory_api",
    hdrs = ["backend_factory.h"],
)

cc_library(
    name = "snapshot_uri_utils",
    hdrs = [
        "snapshot_uri_utils.h",
    ],
    deps = [
        ":common_define",
    ],
)

cc_library(
    name = "common_define",
    srcs = [
        "storage_config.cc",
    ],
    hdrs = [
        "common_define.h",
        "data_storage_backend.h",
        "data_storage_uri.h",
        "kv_meta_uri.h",
        "storage_config.h",
    ],
    deps = [
        "//src/master/common",
        "//src/master/common:service_discovery",
        "//src/master/common:standard_uri",
    ],
)
