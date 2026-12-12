load("@rules_python//python:py_test.bzl", "py_test")

package(default_visibility = ["//visibility:private"])

py_test(
    name = "PythonClientOwnerTest",
    srcs = ["asan_runner.py", "python_client_owner_test.py"],
    args = ["$(location lsan_suppressions.txt)", "$(location python_client_owner_test.py)"],
    data = ["lsan_suppressions.txt"],
    main = "asan_runner.py",
    deps = ["//kv_cache_manager/client/pybind:owner_lifetime_test_lib"],
)

cc_test(
    name = "MetaClientTest",
    srcs = [
        "meta_client_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/client",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "KvMetaClientTest",
    srcs = ["kv_meta_client_test.cc"],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/client:kv_meta_client_impl",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/data_storage:common_define",
        "//kv_cache_manager/protocol/protobuf:service_cc_grpc",
    ],
)

cc_test(
    name = "KvMetaObjectClientTest",
    srcs = ["kv_meta_object_client_test.cc"],
    deps = [
        "//kv_cache_manager/client:kv_meta_object_client_impl",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/data_storage:common_define",
    ],
)

cc_test(
    name = "KvMetaTransferClientTest",
    srcs = ["kv_meta_transfer_client_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/client",
        "//kv_cache_manager/common:unittest",
        "//kv_cache_manager/data_storage:common_define",
        "//kv_cache_manager/client:kv_meta_object_client_impl",
    ],
)

cc_test(
    name = "TransferClientTest",
    srcs = [
        "transfer_client_test.cc",
    ],
    copts = ["-fno-access-control"],
    data = [],
    deps = [
        "//kv_cache_manager/client",
        "//kv_cache_manager/common:unittest",
    ],
)

cc_test(
    name = "ClientAbiTest",
    srcs = [
        "client_abi_test.cc",
    ],
    data = [],
    deps = [
        "//kv_cache_manager/client:common",
        "//kv_cache_manager/common:unittest",
    ],
)

py_binary(
    name = "asan_runner",
    srcs = ["asan_runner.py"],
    visibility = ["//visibility:private"],
)

py_test(
    name = "transfer_client_py_test",
    size = "small",
    srcs = [
        "asan_runner.py",
        "transfer_client_py_test.py",
    ],
    args = [
        "$(location lsan_suppressions.txt)",  # → argv[1]
        "$(location transfer_client_py_test.py)",  # → argv[2]
        # 后续可加 --test_arg="--verbose" 等，会传给真实测试
    ],
    data = ["lsan_suppressions.txt"],
    # 主入口改为 runner
    main = "asan_runner.py",
    deps = [
        "//kv_cache_manager/client/pybind:kvcm_py_client_lib",
    ],
)

py_test(
    name = "KvMetaObjectPythonClientTest",
    size = "small",
    srcs = [
        "asan_runner.py",
        "kv_meta_object_client_py_test.py",
    ],
    args = [
        "$(location lsan_suppressions.txt)",
        "$(location kv_meta_object_client_py_test.py)",
    ],
    data = ["lsan_suppressions.txt"],
    main = "asan_runner.py",
    deps = [
        "//kv_cache_manager/client:kv_meta_object_py_client",
    ],
)
