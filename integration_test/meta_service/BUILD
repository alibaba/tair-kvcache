package(default_visibility = ["//integration_test:__subpackages__"])

py_library(
    name = "meta_interface_cases",
    testonly = True,
    srcs = [
        "meta_interface_cases.py",
    ],
    data = [
        "//src/master:kv_cache_manager_bin",
    ],
    imports = ["../testlib"],
    deps = [
        "//integration_test/admin_service:http_interface_test",
        "//integration_test/testlib:test_base",
    ],
)

py_test(
    name = "http_interface_test",
    srcs = ["http_interface_test.py"],
    data = [],
    tags = ["no-remote-exec"],
    deps = [
        ":meta_interface_cases",
        "//integration_test/testlib:test_base",
        "@pip_cpu//requests",
    ],
)

py_test(
    name = "grpc_interface_test",
    srcs = ["grpc_interface_test.py"],
    data = [],
    imports = [
        ".",
        "../testlib",
    ],
    tags = ["no-remote-exec"],
    deps = [
        ":meta_interface_cases",
        "//integration_test/testlib:test_base",
        "//src/master/protocol/protobuf:meta_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)

py_test(
    name = "test_report_event_snapshot",
    srcs = ["test_report_event_snapshot.py"],
    tags = [
        "manual",
        "no-remote-exec",
    ],
    deps = ["@pip_cpu//requests"],
)

py_binary(
    name = "test_report_event_restart",
    srcs = [
        "test_report_event_restart.py",
        "test_report_event_snapshot.py",
    ],
    tags = [
        "manual",
        "no-remote-exec",
    ],
    deps = ["@pip_cpu//requests"],
)
