load("//bazel:pybind_test.bzl", "pybind_test")

package(default_visibility = ["//visibility:private"])

pybind_test(
    name = "PythonClientOwnerTest",
    src = "python_client_owner_test.py",
    extension = "//kv_cache_manager/client/pybind:kvcm_owner_lifetime_test.so",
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
        "//src/master/common:unittest",
    ],
)

cc_test(
    name = "KvMetaClientTest",
    srcs = ["kv_meta_client_test.cc"],
    linkstatic = True,
    deps = [
        "//kv_cache_manager/client:kv_meta_client_impl",
        "//src/master/common:unittest",
        "//src/master/data_storage:common_define",
        "//src/master/protocol/protobuf:service_cc_grpc",
    ],
)

cc_test(
    name = "KvMetaObjectClientTest",
    srcs = ["kv_meta_object_client_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "@cpp_stub",
        "//kv_cache_manager/client:kv_meta_object_client_impl",
        "//src/master/common:unittest",
        "//src/master/data_storage:common_define",
    ],
)

cc_test(
    name = "KvMetaTransferClientTest",
    srcs = ["kv_meta_transfer_client_test.cc"],
    copts = ["-fno-access-control"],
    deps = [
        "//kv_cache_manager/client",
        "//src/master/common:unittest",
        "//src/master/data_storage:common_define",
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
        "//src/master/common:unittest",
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
        "//src/master/common:unittest",
    ],
)

pybind_test(
    name = "transfer_client_py_test",
    size = "small",
    src = "transfer_client_py_test.py",
    extension = "//kv_cache_manager/client/pybind:kvcm_py_client.so",
    deps = [
        "//kv_cache_manager/client/pybind:kvcm_py_client_lib",
    ],
)

pybind_test(
    name = "KvMetaObjectPythonClientTest",
    size = "small",
    src = "kv_meta_object_client_py_test.py",
    extension = "//kv_cache_manager/client/pybind:kvcm_py_client.so",
    deps = [
        "//kv_cache_manager/client:kv_meta_object_py_client",
    ],
)
