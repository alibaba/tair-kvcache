package(default_visibility = ["//visibility:private"])

cc_library(
    name = "client_test_lib",
    testonly = True,
    srcs = [
        "client_test_base.cc",
    ],
    hdrs = [
        "client_test_base.h",
        "service_process_controller.h",
    ],
    deps = [
        "//kv_cache_manager/client",
        "//src/master/common:logger",
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "client_scheduler_test",
    srcs = [
        "client_scheduler_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [
        "client_test_service_logger.conf",
        "//integration_test:kv_cache_manager_install",
    ],
    deps = [
        ":client_test_lib",
    ],
)

cc_test(
    name = "manager_client_test",
    srcs = [
        "manager_client_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [
        "client_test_service_logger.conf",
        "//integration_test:kv_cache_manager_install",
    ],
    deps = [
        ":client_test_lib",
    ],
)

cc_binary(
    name = "rocksdb_client_probe",
    testonly = True,
    srcs = ["rocksdb_client_probe.cc"],
    visibility = ["//integration_test/meta_replication:__pkg__"],
    deps = ["//kv_cache_manager/client"],
)

py_test(
    name = "rocksdb_client_readiness_test",
    srcs = [
        "rocksdb_client_readiness_test.py",
        "rocksdb_client_restart_test.py",
    ],
    imports = ["."],
)

py_test(
    name = "rocksdb_client_restart_test",
    size = "large",
    srcs = ["rocksdb_client_restart_test.py"],
    args = [
        "--master",
        "$(location //src/master:kv_cache_manager_bin)",
        "--client",
        "$(location :rocksdb_client_probe)",
    ],
    data = [
        ":rocksdb_client_probe",
        "//src/master:kv_cache_manager_bin",
    ],
    tags = ["no-remote-exec"],
)
