package(default_visibility = ["//visibility:private"])

cc_test(
    name = "OptimizerIntegrationTest",
    srcs = [
        "optimizer_integration_test.cc",
    ],
    copts = ["-fno-access-control"],
    deps = [
        "//src/master/common:unittest",
        "//src/master/optimizer:online_optimizer_server",
        "//src/master/protocol/protobuf:service_cc_grpc",
        "//src/master/protocol/protobuf:service_cc_proto",
        "@grpc//:grpc++",
    ],
)

# --- Python Integration Tests ---

py_library(
    name = "optimizer_interface_cases",
    srcs = [
        "optimizer_interface_cases.py",
    ],
    data = [
        "//src/master/optimizer:online_optimizer_server_main",
    ],
    deps = ["//integration_test/testlib:ranged_port_util"],
)

py_test(
    name = "optimizer_http_interface_test",
    srcs = ["http_interface_test.py"],
    data = [
        "//src/master/optimizer:online_optimizer_server_main",
    ],
    main = "http_interface_test.py",
    tags = ["no-remote-exec"],
    deps = [
        ":optimizer_interface_cases",
        "@pip_cpu//requests",
    ],
)

py_test(
    name = "optimizer_grpc_interface_test",
    srcs = ["grpc_interface_test.py"],
    data = [
        "//src/master/optimizer:online_optimizer_server_main",
    ],
    main = "grpc_interface_test.py",
    tags = ["no-remote-exec"],
    deps = [
        ":optimizer_interface_cases",
        "//src/master/protocol/protobuf:optimizer_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)
