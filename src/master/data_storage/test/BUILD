package(default_visibility = ["//visibility:private"])

cc_library(
    name = "storage_recovery",
    testonly = True,
    hdrs = ["storage_recovery.h"],
    visibility = ["//src/master/config/test:__pkg__"],
    deps = ["//src/master/data_storage"],
)

cc_test(
    name = "DataStorageManagerTest",
    srcs = [
        "data_storage_manager_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    linkstatic = True,
    deps = [
        ":storage_recovery",
        "//src/master/data_storage:backend_factory_api",
        "//src/master/common:unittest",
        "@cpp_stub",
        "//src/master/data_storage",
        "//src/master/data_storage:common_define",
    ],
)

cc_test(
    name = "NfsBackendTest",
    srcs = [
        "nfs_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
    ],
)

cc_test(
    name = "Hf3fsBackendTest",
    srcs = [
        "hf3fs_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
    ],
)

cc_test(
    name = "DummyBackendTest",
    srcs = [
        "dummy_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
    ],
)

cc_test(
    name = "StorageConfigTest",
    srcs = [
        "storage_config_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
    ],
)

cc_test(
    name = "EventReportBackendTest",
    srcs = [
        "event_report_backend_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//src/master/common:unittest",
        "//src/master/data_storage",
    ],
)

cc_test(
    name = "SnapshotUriUtilsTest",
    srcs = [
        "snapshot_uri_utils_test.cc",
    ],
    deps = [
        "//src/master/data_storage:snapshot_uri_utils",
        "@com_google_googletest//:gtest_main",
    ],
)
