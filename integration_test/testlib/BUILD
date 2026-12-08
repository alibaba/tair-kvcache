package(default_visibility = ["//integration_test:__subpackages__"])

py_library(
    name = "test_base",
    srcs = [
        "__init__.py",
        "module_base.py",
        "ranged_port_util.py",
        "redis_server.py",
        "test_base.py",
        "worker.py",
        "worker_manager.py",
    ],
    data = [
        "//integration_test:kv_cache_manager_install",
    ],
    imports = [".."],
    deps = [
        "//src/master/protocol/protobuf:admin_service_py_proto",
        "//src/master/protocol/protobuf:meta_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)

py_test(
    name = "TestBaseTest",
    srcs = ["test_base_test.py"],
    main = "test_base_test.py",
    deps = [
        ":test_base",
        "//src/master/protocol/protobuf:admin_service_py_proto",
        "//src/master/protocol/protobuf:meta_service_py_proto",
        "@pip_cpu//grpcio",
        "@pip_cpu//protobuf",
    ],
)
