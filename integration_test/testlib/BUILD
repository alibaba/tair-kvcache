package(default_visibility = ["//integration_test:__subpackages__"])

py_library(
    name = "redis_server",
    srcs = ["redis_server.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "ranged_port_util",
    srcs = ["ranged_port_util.py"],
)

py_library(
    name = "test_base",
    srcs = [
        "__init__.py",
        "module_base.py",
        "test_base.py",
        "worker.py",
        "worker_manager.py",
    ],
    data = [
        "//integration_test:kv_cache_manager_install",
    ],
    imports = [".."],
    deps = [
        ":ranged_port_util",
        ":redis_server",
    ],
)

py_test(
    name = "TestBaseTest",
    srcs = ["test_base_test.py"],
    main = "test_base_test.py",
    deps = [
        ":ranged_port_util",
        ":test_base",
    ],
)
